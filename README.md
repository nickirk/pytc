<p align="left">
  <img src="https://raw.githubusercontent.com/nickirk/pytc/main/assets/pytc-logo.svg" alt="PyTC logo" width="280">
</p>

# PyTC

![CI](https://github.com/nickirk/pytc/actions/workflows/ci.yml/badge.svg)
[![Documentation](https://img.shields.io/badge/docs-online-brightgreen.svg)](https://nickirk.github.io/pytc-docs/)
![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)

**Py**thon **T**oolkit for **C**orrelation

PyTC provides transcorrelated and adaptive low-rank methods for electronic
structure calculations. It uses PySCF mean-field references and JAX for
automatic differentiation and accelerator-backed tensor operations.

Documentation: https://nickirk.github.io/pytc-docs/

## Development provenance

PyTC was initiated in Prof. Ali Alavi's group at the Max Planck Institute for Solid State Research, where the early-stage development of the transcorrelated-method infrastructure took place. Its current development is based in Prof. Tianyu Zhu's group at Yale University.

## Features

### Transcorrelated methods

- **Modular Jastrow factors**: Boys-Handy, Nuclear Cusp, Neural Network (EE/EN/EEN), REXP, Polynomial, and Composite
- **JAX-based automatic differentiation** for Jastrow gradients and Laplacians via [folx](https://github.com/microsoft/folx)
- **VMC-based Jastrow optimization** with second-order Newton and first-order machine learning optimizers, e.g. Adam
- **GPU acceleration** via JAX for both VMC sampling and integral calculations using multiple GPUs
- **Transcorrelated integrals**: K1, K2, K3 two-body and xTC approximated three-body integrals
- **Interpolative Separable Density Fitting (ISDF)** for efficient integral calculations — empirical T ∝ n_orb^1.76 scaling, demonstrated past 1200 orbitals on a single B200 GPU
- **JAX-native xTC-CCSD** using PySCF mean-field objects and PyTC transcorrelated integrals

### Adaptive low-rank correlation

- **Basis-update and Galerkin (BUG) solvers** for density-fitted MP2, direct
  RPA, and CCSD. They represent doubles amplitudes in a low-rank pair basis
  and adapt its rank using a truncation threshold.
- **Projected perturbative triples** for evaluating the (T) correction from
  the factorized CCSD doubles.

## Dependencies

- Python >= 3.10
- numpy
- scipy
- jax (autodiff and GPU acceleration)
  > **Note**: To run on GPUs, you must install the correct version of JAX. See the [JAX installation guide](https://github.com/google/jax#installation).
  > For example, for CUDA 12:
  > ```bash
  > pip install -U "jax[cuda12]"
  > ```
- flax (neural network)
- folx (≥0.2.22, installed automatically as a dependency)
- optax (machine learning optimizers)
- pyscf
- h5py
- psutil

## Installation

**Requirements**: Python >= 3.10

Install from PyPI:

```bash
python -m pip install pytc-qc
```

The PyPI distribution is named `pytc-qc`; the Python import package remains `pytc`.

For GPU support (CUDA 12):

```bash
python -m pip install pytc-qc
python -m pip install -U "jax[cuda12]"
```

For source checkout / development install, see the [installation guide](https://nickirk.github.io/pytc-docs/installation.html).

## Quick Start

### Transcorrelated CCSD

```python
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from pyscf import gto, scf

from pytc import xtc
from pytc.jastrow import rexp
from pytc.solver import jax_xtc_ccsd

# Set up molecule
mol = gto.M(atom='O 0 0 0; H 0 1 0; H 0 0 1', basis='ccpvdz')
mf = scf.RHF(mol)
mf.kernel()

# Create Jastrow factor
my_jastrow = rexp.REXP()
jastrow_params = {'alpha': jnp.array([1.0])}

# Exact XTC (for small systems)
my_xtc = xtc.XTC.from_pyscf(mf, my_jastrow, grid_lvl=2)
eris_exact = my_xtc.make_eris(mf, jastrow_params)

# ISDF-accelerated XTC (scales to large systems)
n_rank = 10 * my_xtc.n_orb  # ISDF rank
my_isdf_xtc = xtc.ISDFXTC.from_xtc(my_xtc, n_rank=n_rank)
my_isdf_xtc = my_isdf_xtc.isdf(jastrow_params)
eris_isdf = my_isdf_xtc.make_eris(mf, jastrow_params)

# Run xTC-CCSD with pytc's own JAX-native solver
mycc = jax_xtc_ccsd.RCCSD(mf, my_isdf_xtc, jastrow_params)
e_corr, t1, t2 = mycc.kernel(eris=eris_isdf)
```

See the [quickstart guide](https://nickirk.github.io/pytc-docs/quickstart.html) for additional examples and explanations.

### Adaptive low-rank CCSD

Use a checkout or release that includes the BUG solvers.

```python
import jax
jax.config.update("jax_enable_x64", True)
from pyscf import gto, scf

from pytc.solver.bug_ccsd import low_rank_ccsd

mol = gto.M(atom="O 0 0 0; H 0 1 0; H 0 0 1", basis="6-31g")
mf = scf.RHF(mol).density_fit().run()
result = low_rank_ccsd(mf, tau=1e-6)
print(f"Correlation energy: {result.energy:.10f} Eh")
```

See the [complete BUG-CCSD example](pytc/examples/08_adaptive_low_rank_bug_ccsd.py)
for a comparison with PySCF DF-CCSD.

## Code Overview


<div align="center">

```mermaid
flowchart TD
    PySCF["🔬 PySCF — gto.Mole · scf.RHF"]

    subgraph jastrow["pytc.jastrow"]
        J["BoysHandy · NuclearCusp · NeuralNet · REXP"]
    end

    subgraph ansatz["pytc.ansatz"]
        SJ["SlaterJastrow = SlaterDet + Jastrow"]
    end

    subgraph vmc["pytc.vmc"]
        V["Metropolis sampler — SR / Adam optimizer"]
    end

    subgraph xtc["pytc.xtc · kmat · df"]
        X["XTC exact / ISDFXTC D & X kernels / K1 · K3"]
    end

    subgraph solver["pytc.solver"]
        S["RCCSD — non-Hermitian CCSD"]
        B["BUG MP2 · direct RPA · CCSD · projected (T)"]
    end

    PySCF --> jastrow
    PySCF --> ansatz
    jastrow --> ansatz
    ansatz -->|VMC optimize| vmc
    vmc -->|optimized params| xtc
    jastrow -->|Jastrow factor| xtc
    xtc -->|transcorrelated integrals| S
    PySCF -->|mean field| S
    PySCF -->|density-fitted mean field| B
```

</div>

## Usage

See [the examples directory](pytc/examples) for runnable workflows.

### Transcorrelated methods

- `01_vmc_optimize_jastrow.py` — reference-variance VMC Jastrow optimization
- `02_load_and_average_jastrow_params.py` — Polyak–Ruppert parameter averaging
- `03_dense_xtc_ccsd.py` — dense (non-ISDF) xTC-CCSD
- `04_isdf_xtc_ccsd.py` — ISDF xTC-CCSD (vs. 03's dense reference)
- `05_make_fno_xtc_ccsd.py` — FNO (MP2 natural-orbital) truncation scan
- `06_rank_m_x_factor_direct_ccsd.py` — rank-M X and factor-direct ISDF xTC-CCSD

### Adaptive low-rank correlation

- [07 — direct RPA](pytc/examples/07_adaptive_low_rank_bug_rpa.py)
- [08 — CCSD](pytc/examples/08_adaptive_low_rank_bug_ccsd.py)
- [09 — MP2](pytc/examples/09_adaptive_low_rank_bug_mp2.py)
- [10 — CCSD with projected (T)](pytc/examples/10_adaptive_low_rank_bug_ccsd_t.py)

To run the tests:
```bash
python -m unittest discover -v
```

## Publications

- **Interpolative Separable Density-Fitting for Transcorrelated Hamiltonians** — Ke Liao, Yifan Cheng, Werner Dobrautz, Tianyu Zhu, and Ali Alavi. [arXiv:2607.17314 (2026)](https://arxiv.org/abs/2607.17314)

## Contributing

Contributions are welcome! Here's how you can help:

### Reporting Issues
- Use the [GitHub Issues](https://github.com/nickirk/pytc/issues) page to report bugs or request features
- Include a minimal reproducible example when reporting bugs
- Describe the expected vs. actual behavior

### Submitting Pull Requests
1. Fork the repository and create a feature branch
2. Make your changes, following the existing code style
3. **Run the tests** before submitting:
   ```bash
   python -m unittest discover -v
   ```
4. Submit a pull request with a clear description of your changes

### Code Style
- Follow the existing code conventions in the repository
- Use type hints where appropriate
- Add docstrings to new functions and classes

## For AI Agents

If you are an AI coding assistant working on this repository, please read the documentation in the `.agents/` directory before proceeding. This directory contains important rules, architecture details, and step-by-step workflows.

- `.agents/rules.md`: Core conventions and constraints for `pytc`.
- `.agents/ARCHITECTURE.md`: High-level explanation of the codebase structure.
- `.agents/workflows/`: Checklists and standardized processes for adding code (e.g., adding a new Jastrow factor, creating PRs).
