# Supplementary Coupled 2D Two-Field Elliptic PDE Benchmark

This directory contains the standalone, self-contained Python verification script and numerical results for the supplementary coupled 2D two-field mixed-scale elliptic PDE benchmark ($n \in \{128, 288, 512, 800\}$, SuperLU fill ratios $2.97\times\text{--}5.13\times$) reported in Section 4.1 (Table 8) of the manuscript *"Verified Error Bounds for Route-Specific Responses to Sparse Operator Perturbations"*.

## Contents
- `coupled_2d_pde_benchmark.py`: Pure Python (`numpy`, `scipy`, `mpmath`, `fractions`) script implementing exact binary64 dyadic reconstruction, 50-digit outward interval arithmetic (`mpmath.iv`), diagonal-block Lemma 1 certificates, positive-vector vs. least universal field-block envelopes, in-house constituent verified-solve baseline, and 60-digit iterative-refinement reference error evaluation.
- `coupled_2d_pde_results.json`: Archived output table across $m \in \{8, 12, 16, 20\}$ ($n = 2m^2 \in \{128, 288, 512, 800\}$) with zero enclosure violations.

## Usage
```bash
python coupled_2d_pde_benchmark.py
```

No proprietary solver binaries, confidential meshes, or engineering project data are included.
