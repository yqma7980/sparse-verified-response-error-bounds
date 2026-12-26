# Release Notes

## Version 3.0.0 - 2026-12-26

- Unified all verification, scaling, reference-error, and figure pipelines on compiled C-Arb (`python-flint 0.9.0`) ball and exact rational (`fmpq`) arithmetic (`128/256/512`-bit ladder).
- Added deterministic power-of-two Ruiz diagonal equilibration and compiled `arb_mat` active-submatrix factor-defect column strips and residual-corrected row strips (zero dense $n\times n$ intermediate allocation).
- Added columnwise residual-corrected block actions (`LE-RC`), validating mesh-independent contraction on 8-grid $h^{-2}$-refined coupled 2D/3D elliptic PDEs ($\rho(\bar{\Gamma}^{\mathrm{rc}}) < 0.038$) and reducing poromechanics FE tangent (`M8`, `M16`) response effectivities to `7.96` and `7.68`.
- Expanded deterministic graph, fail-closed, resource-guard, and adversarial outward-rounding suite to `21/21` passing tests and verified 256-bit C-Arb reference errors across all 17/17 coupled 2D/3D PDE grids (`n <= 4050`, zero violations).

- **Version 3.0.0 DOI**: <https://doi.org/10.5281/zenodo.25652230>
- **Version 1.1.0 DOI**: <https://doi.org/10.5281/zenodo.22258451>
- **Concept DOI (all versions)**: <https://doi.org/10.5281/zenodo.21906945>
