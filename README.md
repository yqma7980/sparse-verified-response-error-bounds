# Verified Error Bounds for Route-Specific Responses to Sparse Operator Perturbations

Public reproducibility repository (Release **v3.0.0**) accompanying the manuscript:

> **Verified Error Bounds for Route-Specific Responses to Sparse Operator Perturbations**
> Bing Liang, Yangqi Ma, Weiji Sun, and Shi He

## Overview

This repository provides the unified C-Arb (`python-flint`) outward midpoint-radius ball and exact rational (`fmpq`) verification engine, deterministic adversarial test suite, and benchmark datasets for certifying finite-precision errors in route-specific responses $d_\star = x_{g,\star} - x_\star$ to sparse operator perturbations $(\widehat{A} + \Delta\widehat{A}) x_{g,\star} = b$ versus $\widehat{A} x_\star = b$ without forming $\widehat{A}^{-1}$ or dense $n\times n$ intermediates.

### Highlights in Release v3.0.0 (`v3_bit_release/`)

- **`v3_bit_release/code/arb_verified_engine.py`**: Unified C-Arb (`python-flint 0.9.0`) engine with deterministic power-of-two Ruiz diagonal equilibration, compiled `arb_mat` active-submatrix factor-defect column strips, exact dyadic binary64 subtraction reconstruction, outward rational/ball M-matrix least universal block envelopes, columnwise residual-corrected block actions (`LE-RC`) evaluated in active-column sparse row strips (zero dense $n\times n$ intermediate allocation), and all four fail-closed resource guards (`WALL`, `MEM`, `FILL`, `NNZ`).
- **`v3_bit_release/code/test_engine_soundness.py`**: Complete 21-test deterministic graph-composition, fail-closed, resource-guard, and adversarial outward-rounding suite (`21/21 PASS`).
- **`v3_bit_release/code/run_bit_benchmarks.py` & `results/`**:
  - 9-grid reaction-dominated coupled 2D ($n=128\text{--}4050$, fill up to $9.23\times$) and 3D ($n=432\text{--}2000$, fill up to $17.63\times$) mixed-scale PDE size ladders;
  - 8-grid mesh-refined $h^{-2}$-scaled coupled 2D ($n=128\text{--}2048$) and 3D ($n=432\text{--}2000$) elliptic PDE benchmarks validating mesh-independent contraction $\rho(\bar{\Gamma}^{\mathrm{rc}}) < 0.038$;
  - Coupled multiphase poromechanics finite-element tangent operators `M8` ($n=196$) and `M16` ($n=900$) (`v3_bit_release/data/`), achieving $\rho(\bar{\Gamma}^{\mathrm{rc}}) = 0.01505$ and $0.01786$ and response effectivities $7.96$ and $7.68$ (zero enclosure violations across all reference-verified cases).
- **`v3_bit_release/code/make_bit_figures.py`**: Publication-grade vector figure generator (`Fig1.pdf`--`Fig5.pdf`) with automated PyMuPDF font and glyph auditing.
- **`v3_bit_release/Online_Resource_1_BIT.pdf`**: Supplementary Information (`Tables S1`--`S8`).

Earlier v1.0.0 / v1.1.0 80-case decoupled algebraic benchmark records remain preserved in the repository root for archival continuity.

## Quick Reproduction

```bash
python -m pip install -r requirements.txt
python v3_bit_release/code/test_engine_soundness.py
python v3_bit_release/code/run_bit_benchmarks.py
python v3_bit_release/code/make_bit_figures.py
```

## Permanent Archival DOIs

- **Zenodo Version 3.0.0 DOI**: <https://doi.org/10.5281/zenodo.25652230>
- **Zenodo Version 1.1.0 DOI (80-case algebraic records)**: <https://doi.org/10.5281/zenodo.22258451>
- **Zenodo Concept DOI (all versions)**: <https://doi.org/10.5281/zenodo.21906945>
- **Related M8/M16 FE tangent operand record**: <https://doi.org/10.5281/zenodo.21870862>

## Confidentiality & License

No proprietary solver binaries, Abaqus UEL sources, confidential engineering data, or manuscript correspondence are included. Source code is released under the MIT License (`LICENSE-CODE`); data and documentation are released under CC BY 4.0 (`LICENSE-DATA`).
