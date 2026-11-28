#!/usr/bin/env python3
"""BUG-dRPA (adaptive low-rank direct RPA) on H2O/cc-pVDZ against PySCF's RPA.

Run with JAX_ENABLE_X64=1.  The relative truncation tau sets the retained rank;
at tau = 1e-6 the energy matches the frequency-integration dRPA.
"""

import numpy as np
from pyscf import gto, scf
from pyscf.gw import rpa

from pytc.solver.bug_rpa import low_rank_rpa


def main() -> None:
    molecule = gto.M(
        atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587",
        basis="cc-pvdz",
        verbose=0,
    )
    mean_field = scf.RHF(molecule).density_fit().run(conv_tol=1e-10)
    nocc = molecule.nelectron // 2
    n_pair = nocc * (mean_field.mo_coeff.shape[1] - nocc)

    print("   tau   rank  iterations       correlation energy")
    for tau in (1e-2, 1e-4, 1e-6):
        result = low_rank_rpa(mean_field, tau=tau)
        print(f" {tau:5.0e} {result.S.size:6d} {result.iterations:11d}"
              f" {result.energy:24.12f}")
    # PySCF takes log(det(1 - Pi)); det under/overflows at some grid points,
    # which numpy reports, without affecting the energy.
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        reference = rpa.RPA(mean_field).kernel(nw=80)
    print(f"\nfull pair dimension {n_pair}")
    print(f"BUG-dRPA (tau 1e-6): {result.energy:.10f}\nPySCF dRPA (80 pt):  {reference:.10f}")


if __name__ == "__main__":
    main()
