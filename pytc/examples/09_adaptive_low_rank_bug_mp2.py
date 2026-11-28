#!/usr/bin/env python3
"""BUG-MP2 (adaptive low-rank MP2) on H2O/cc-pVDZ against PySCF DF-MP2.

Run with JAX_ENABLE_X64=1.  The relative truncation tau sets the retained rank;
at tau = 1e-6 the energy is the DF-MP2 energy.
"""

from pyscf import gto, mp, scf

from pytc.solver.bug_mp2 import low_rank_mp2


def main() -> None:
    molecule = gto.M(
        atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587",
        basis="cc-pvdz",
        verbose=0,
    )
    mean_field = scf.RHF(molecule).density_fit().run(conv_tol=1e-10)

    print("   tau   rank  iterations       correlation energy")
    for tau in (1e-2, 1e-4, 1e-6):
        result = low_rank_mp2(mean_field, tau=tau)
        print(f" {tau:5.0e} {result.S.size:6d} {result.iterations:11d}"
              f" {result.energy:24.12f}")
    reference = mp.MP2(mean_field).run().e_corr
    print(f"\nBUG-MP2 (tau 1e-6): {result.energy:.10f}\nPySCF DF-MP2:       {reference:.10f}")


if __name__ == "__main__":
    main()
