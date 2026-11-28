"""BUG-(T): perturbative triples from the factorized T2 alone.

E(T) is evaluated without ever forming T3 or the W intermediate.  The doubles
arrive from the BUG solver already factored as t2 = U S U^T, and (T) is built
by projecting into that pair basis, dividing by the denominator exactly in the
projected space, and contracting the r x r x r cores.

Cost: N^5 to assemble the cores, N^6 for the energy contraction, N^4 memory.
Canonical (T) is N^7.

Contraction orders are written out by hand, one chain per permutation class.
A greedy pairwise rule was tried first and rejected: it prefers pairing the two
U factors over folding a core into a U, and that locally-cheapest first move
forces an r^4 intermediate later.  A search over orderings is not a derivation.

The energy path uses explicit packed GEMMs.  The two inverse cycles and three
transpositions are fused by linearity in their permuted C_hat operand, reducing
the expensive chains from seven to three.  Occupied blocks of the packed
pair-overlap matrix are streamed with lax.scan so XLA can reuse their storage.
"""
import itertools

import jax.numpy as jnp
import numpy as np
from jax import lax

from pytc.solver.bug_core import extract_df_factors, require_float64


def low_rank_t(mf, ccsd, frozen=0, block_q=8, block_v=8, block_o=4):
    """(T) correction for a converged BUG-CCSD result, like pyscf's ``ccsd_t``.

    ``ccsd`` is the :class:`~pytc.solver.bug_core.LowRankResult` of
    :func:`pytc.solver.bug_ccsd.low_rank_ccsd` run with the same ``frozen``.
    """
    require_float64()
    ncore = int(frozen)
    nocc = mf.mol.nelectron // 2 - ncore
    mo_coeff = np.asarray(mf.mo_coeff)[:, ncore:]
    mo_e = np.asarray(mf.mo_energy)[ncore:]
    nvir = mo_coeff.shape[1] - nocc
    B_oo, B_ov, B_vv = extract_df_factors(mf, nocc, mo_coeff=mo_coeff)
    fock = mo_coeff.T @ np.asarray(mf.get_fock()) @ mo_coeff
    U = jnp.reshape(ccsd.U, (nocc, nvir, -1))
    C_W = core_W_blocked(U, ccsd.S, B_oo, B_ov, B_vv, block_q)
    C_V = core_V(U, ccsd.S, ccsd.t1, fock[nocc:, :nocc], B_ov)
    C_hat, _ = sylvester_divide(C_W + 0.5 * C_V, U, mo_e, nocc)
    return float(energy(C_W, C_hat, U, block_v, block_o))


# ---------------------------------------------------------------- cores ----
def core_W(U, S, B_oo, B_ov, B_vv):
    """Projected W core C[x,x',x''], independently validated to 1e-15."""
    return core_W_blocked(U, S, B_oo, B_ov, B_vv, B_ov.shape[-1])


def core_W_blocked(U, S, B_oo, B_ov, B_vv, block_q=8):
    """Projected W core, streaming the Q-carried N^4 G/H tensors in aux blocks."""
    o, v, r = U.shape
    n = o * v
    nq = B_ov.shape[-1]
    U, S = jnp.asarray(U), jnp.asarray(S)
    P = U.reshape(n, r)
    b = jnp.asarray(B_ov).reshape(n, nq).T @ P                 # [Q,x]
    Uv = U.transpose(1, 0, 2).reshape(v, o * r)
    Uo = U.reshape(o, v * r)
    C = jnp.zeros((r, r, r), dtype=P.dtype)
    for q0 in range(0, nq, block_q):
        q1 = min(nq, q0 + block_q)
        qb = q1 - q0
        # G[q,y,j,b] = B_vv[a,b,q] U[j,a,y]
        Bv = jnp.asarray(B_vv[:, :, q0:q1]).transpose(2, 1, 0).reshape(qb * v, v)
        G = (Bv @ Uv).reshape(qb, v, o, r).transpose(0, 3, 2, 1).reshape(qb * r, n)
        g = (G @ P).reshape(qb, r, r)
        # H[q,y,i,b] = B_oo[i,j,q] U[j,b,y]
        Bo = jnp.asarray(B_oo[:, :, q0:q1]).transpose(2, 0, 1).reshape(qb * o, o)
        H = (Bo @ Uo).reshape(qb, o, v, r).transpose(0, 3, 1, 2).reshape(qb * r, n)
        h = (H @ P).reshape(qb, r, r)
        C = C + (b[q0:q1].T @ (g - h).reshape(qb, r * r)).reshape(r, r, r).transpose(0, 2, 1)
    return C * S[None, None, :]


def core_V(U, S, t1, fvo, B_ov):
    """Projected V core.  V = (ia|jb) t1[k,c] + t2[i,j,a,b] f[c,k]."""
    P = jnp.asarray(U).reshape(-1, U.shape[-1])
    b = jnp.asarray(B_ov).reshape(-1, B_ov.shape[-1]).T @ P
    tau = P.T @ jnp.asarray(t1).reshape(-1)
    phi = P.T @ jnp.asarray(fvo).T.reshape(-1)
    C = (b.T @ b)[:, :, None] * tau[None, None, :]
    idx = jnp.arange(U.shape[-1])
    return C.at[idx, idx, :].add(jnp.asarray(S)[:, None] * phi[None, :])


def sylvester_divide(C, U, mo_e, nocc, block_r=8):
    """Divide the core by D = d_P + d_Q + d_R exactly, in the projected space.

    d_(ia) = e_i - e_a is diagonal in the PAIR index, so one r x r eigh serves.
    D is also PAIRING-INVARIANT (a plain sum over six orbitals), so the same
    rotation is valid in every re-pairing.
    """
    o, v, r = U.shape
    d = jnp.asarray(mo_e[:nocc][:, None] - mo_e[nocc:][None, :]).reshape(o * v)
    P = jnp.asarray(U).reshape(o * v, r)
    A = (P * d[:, None]).T @ P
    lam, Vr = jnp.linalg.eigh(0.5 * (A + A.T))

    def rot(X, M):  # one mode at a time: three r^4 GEMMs
        for _ in range(3):
            X = (X.reshape(r, r * r).T @ M).reshape(r, r, r)
        return X
    Cr = rot(jnp.asarray(C), Vr)
    lam23 = lam[:, None] + lam[None, :]
    for i0 in range(0, r, block_r):
        i1 = min(r, i0 + block_r)
        Cr = Cr.at[i0:i1].divide(lam[i0:i1, None, None] + lam23[None, :, :])
    return rot(Cr, Vr.T), Vr


# ------------------------------------------------------------- energy ------
def symmetrize_core_W(C_W):
    """Return the sum, rather than the average, of all six permutations."""
    C_W = jnp.asarray(C_W)
    return sum(C_W.transpose(p) for p in itertools.permutations((0, 1, 2)))


def prepare_energy(C_W, C_hat):
    """The symmetrised W core, the two folded C_hat operands and the identity term."""
    C_sym = symmetrize_core_W(C_W)
    C_hat = jnp.asarray(C_hat)
    et = 4.0 * jnp.dot(C_sym.reshape(-1), C_hat.reshape(-1))
    Ch_cycle = C_hat.transpose(1, 2, 0) + C_hat.transpose(2, 1, 0)
    return et, C_sym, Ch_cycle, Ch_cycle + C_hat.transpose(0, 2, 1)


def energy(C_W, C_hat, U, block_v=8, block_o=4):
    """Fused (T) energy from the W core and the divided core ``C_hat``.

    ``block_v`` and ``block_o`` are static under ``jax.jit``."""
    return energy_prepared(*prepare_energy(C_W, C_hat), U, block_v, block_o)


def energy_prepared(et, C_sym, Ch_cycle, Ch_trans, U, block_v=8, block_o=4):
    """(T) energy from the cores packed by :func:`prepare_energy`."""
    et = energy_cycle(et, C_sym, Ch_cycle, U, block_v, block_o)
    t_trans = energy_trans(C_sym, Ch_trans, U, block_v, block_o)
    return 2 * (et - 2.0 * t_trans)


def _energy_layout(U, block_v, block_o):

    U = jnp.asarray(U)
    o, v, r = U.shape
    nblock_v = (v + block_v - 1) // block_v
    nblock_o = (o + block_o - 1) // block_o
    vpad = nblock_v * block_v
    opad = nblock_o * block_o
    U = jnp.pad(U, ((0, opad - o), (0, vpad - v), (0, 0)))
    Up = jnp.transpose(U, (0, 2, 1)).reshape(opad * r, vpad)
    return U, Up, nblock_v, nblock_o, vpad, opad, r


def _energy_pair_block(U, Up, io, block_o, vpad, opad, r):

    Uj = lax.dynamic_slice(U, (io * block_o, 0, 0),
                           (block_o, vpad, r))
    Ujg = jnp.transpose(Uj, (0, 2, 1)).reshape(block_o * r, vpad)
    Pj = (Up @ Ujg.T).reshape(opad, r, block_o, r)
    return jnp.transpose(Pj, (1, 2, 0, 3))


def energy_cycle(et, C_sym, Ch_cycle, U, block_v=8, block_o=4):
    """Identity plus inverse-cycle phase of the prepared GPU energy."""

    if block_v < 1 or block_o < 1:
        raise ValueError("block sizes must be positive")
    et = jnp.asarray(et)
    C_sym = jnp.asarray(C_sym)
    Ch_cycle = jnp.asarray(Ch_cycle)
    U, Up, nblock_v, nblock_o, vpad, opad, r = _energy_layout(
        U, block_v, block_o)
    Ch_cycle_g = Ch_cycle.reshape(r * r, r)
    Csg_cycle = C_sym.reshape(r, r * r)

    def cycle_step(acc, ib):
        Ub = lax.dynamic_slice(U, (0, ib * block_v, 0),
                               (opad, block_v, r))
        A = (Ub.reshape(opad * block_v, r) @ Csg_cycle).reshape(
            opad, block_v, r, r)
        Ag = jnp.transpose(A, (0, 3, 1, 2)).reshape(
            opad * r, block_v * r)

        def occupied_step(val, io):
            Pj = _energy_pair_block(
                U, Up, io, block_o, vpad, opad, r)
            T1 = (Pj.reshape(r * block_o, opad * r) @ Ag).reshape(
                r, block_o, block_v, r)
            T1g = jnp.transpose(T1, (0, 2, 1, 3)).reshape(
                r * block_v, block_o * r)
            # Pj[x,j,m,y] -> rows (j,x), columns (y,m).
            Pjt = jnp.transpose(Pj, (1, 0, 3, 2)).reshape(
                block_o * r, r * opad)
            T2 = (T1g @ Pjt).reshape(r, block_v, r, opad)
            T2g = jnp.transpose(T2, (3, 1, 0, 2)).reshape(
                opad * block_v, r * r)
            T3 = (T2g @ Ch_cycle_g).reshape(opad, block_v, r)
            return val + jnp.dot(T3.reshape(-1), Ub.reshape(-1)), None

        val, _ = lax.scan(occupied_step, jnp.zeros_like(acc),
                          jnp.arange(nblock_o))
        return acc + val, None

    et, _ = lax.scan(cycle_step, et, jnp.arange(nblock_v))
    return et


def energy_trans(C_sym, Ch_trans, U, block_v=8, block_o=4):
    """Transposition phase of the prepared GPU energy."""

    if block_v < 1 or block_o < 1:
        raise ValueError("block sizes must be positive")
    C_sym = jnp.asarray(C_sym)
    Ch_trans = jnp.asarray(Ch_trans)
    U, Up, nblock_v, nblock_o, vpad, opad, r = _energy_layout(
        U, block_v, block_o)
    Chg = Ch_trans.reshape(r * r, r)
    # C_sym is invariant to every index permutation, so this is the same
    # matrix as transpose(C_sym, (0, 2, 1)).reshape(r*r, r) without a copy.
    Csg_trans = C_sym.reshape(r * r, r)

    def trans_step(acc, ib):
        Ub = lax.dynamic_slice(U, (0, ib * block_v, 0),
                               (opad, block_v, r))
        Ubg = jnp.transpose(Ub, (2, 0, 1)).reshape(
            r, opad * block_v)
        P1 = (Csg_trans @ Ubg).reshape(r, r, opad, block_v)
        P1g = jnp.transpose(P1, (0, 3, 1, 2)).reshape(
            r * block_v, r, opad)
        P2 = (Chg @ Ubg).reshape(r, r, opad, block_v)
        P2g = jnp.transpose(P2, (0, 3, 2, 1))

        def occupied_step(val, io):
            Pj = _energy_pair_block(
                U, Up, io, block_o, vpad, opad, r).reshape(
                    r * block_o, opad * r)
            P1j = lax.dynamic_slice(P1g, (0, 0, io * block_o),
                                    (r * block_v, r, block_o))
            Q = (P1j.reshape(r * block_v, r * block_o) @ Pj).reshape(
                r, block_v, opad, r)
            return val + jnp.dot(Q.reshape(-1), P2g.reshape(-1)), None

        val, _ = lax.scan(occupied_step, jnp.zeros_like(acc),
                          jnp.arange(nblock_o))
        return acc + val, None

    t_trans, _ = lax.scan(
        trans_step, jnp.array(0.0, dtype=C_sym.dtype),
        jnp.arange(nblock_v))
    return t_trans
