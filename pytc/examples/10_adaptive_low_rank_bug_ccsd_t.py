#!/usr/bin/env python3
"""BUG-CCSD(T) on H2O/cc-pVDZ against PySCF DF-CCSD(T).

Run with JAX_ENABLE_X64=1.  The (T) correction is evaluated from the factored
doubles of BUG-CCSD; at a tight truncation it is PySCF's (T).
"""

from pyscf import cc, gto, scf

from pytc.solver.bug_ccsd import low_rank_ccsd
from pytc.solver.bug_t import low_rank_t


def main() -> None:
    molecule = gto.M(
        atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587",
        basis="cc-pvdz",
        verbose=0,
    )
    mean_field = scf.RHF(molecule).density_fit().run(conv_tol=1e-10)

    ccsd = low_rank_ccsd(mean_field, tau=1e-6, maxiter=60, damp=1.0, aug_precond="jacobi",
                         aug_sel="svd", aug_warmup=True, aug_k=16)
    e_t = low_rank_t(mean_field, ccsd)
    print(f"BUG-CCSD rank {ccsd.S.size} of {ccsd.diagnostics['full_pair_dimension']}")

    reference = cc.RCCSD(mean_field).run(conv_tol=1e-10)
    print(f"\n          {'CCSD':>16} {'(T)':>16}")
    print(f"BUG       {ccsd.energy:16.10f} {e_t:16.10f}")
    print(f"PySCF     {reference.e_corr:16.10f} {reference.ccsd_t():16.10f}")


if __name__ == "__main__":
    main()
