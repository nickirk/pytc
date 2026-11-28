#!/usr/bin/env python3
"""BUG-CCSD (adaptive low-rank RCCSD) on H2O/cc-pVDZ against PySCF DF-CCSD.

Run with JAX_ENABLE_X64=1.  At a tight truncation the retained rank reaches
the full pair dimension and the energy is the DF-CCSD energy.
"""

from pyscf import cc, gto, scf

from pytc.solver.bug_ccsd import low_rank_ccsd


def main() -> None:
    molecule = gto.M(
        atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587",
        basis="cc-pvdz",
        verbose=0,
    )
    mean_field = scf.RHF(molecule).density_fit().run(conv_tol=1e-10)

    print(" iter   rank       correlation energy")

    def report(state: dict[str, object]) -> None:
        print(f" {int(state['iteration']) + 1:4d} {int(state['rank']):6d}"
              f" {float(state['energy']):24.12f}")

    for tau in (1e-2, 1e-6):
        print(f"\ntau = {tau:g}")
        result = low_rank_ccsd(mean_field, tau=tau, maxiter=60, damp=1.0, aug_precond="jacobi",
                               aug_sel="svd", aug_warmup=True, aug_k=16, callback=report)
        energy = result.energy
        print(f"final rank {result.S.size} of {result.diagnostics['full_pair_dimension']}")
    reference = cc.RCCSD(mean_field).run(conv_tol=1e-10).e_corr
    print(f"\nBUG-CCSD (tau 1e-6): {energy:.10f}\nPySCF DF-CCSD:       {reference:.10f}")


if __name__ == "__main__":
    main()
