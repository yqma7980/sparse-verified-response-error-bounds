# Compositional sparse certificates and minimal block envelopes

This is version 1.1.0 of the non-confidential reproducibility artifact for the
manuscript:

> Compositional Sparse Certificates and Minimal Block Envelopes for
> Route-Specific Perturbation Responses

Version 1.1.0 retains the complete version 1.0.0 benchmark, implementation,
finite-range performance records, figures, environment metadata, and provenance.
It adds the post-review R2 evidence under `r2_update/`.

## Scientific scope

The artifact supports reproducible inspection of sparse response-error
certificates for two algebraically equivalent response routes. It separates
certificate availability from effectivity and records explicit inconclusive
outcomes when a sufficient condition is not established.

The release does not claim asymptotic scalability, superiority over a public
verified sparse solver, universal block availability, nonlinear-solver benefit,
perturbation safety, or general engineering qualification.

## Contents

- `code/`: version 1.0.0 certificate, benchmark, reference, scalability, and
  plotting sources.
- `data/`: the frozen 80-route-case benchmark, sparse-range records, and
  machine-readable figure and table inputs from version 1.0.0.
- `r2_update/code/`: the outward least-envelope implementation, fail-closed
  operation-graph checker, route-selection analysis, and replay utilities.
- `r2_update/protocol/`: the frozen R2 arithmetic, input, aggregation, and stop
  rules.
- `r2_update/results/`: accepted E1-E5 tables, reports, and the complete R2
  end-to-end replay record.
- `r2_update/e4_inputs/`: compact public derivatives needed to reproduce the
  M8/M16 same-one-norm audit. Source and derivative hashes are recorded in
  `E4_INPUT_PROVENANCE.json`.
- `MANIFEST_SHA256.csv`: SHA-256, byte size, and relative path for every other
  file in this version.

## R2 result boundary

The R2 replay uses the same 80 archived route cases as version 1.0.0 and creates
no new benchmark case. The least block envelope was available for all 256
eligible block nodes, and the final certificate improved in 61 of 80 route
cases without a reference-error violation. Post-evaluation route selection used
no truth value or runtime and selected 37 response-equation and three
direct-difference results across 40 common-target pairs. All 12 deterministic
operation-graph boundary tests passed. The public-solver comparison remains
`NO_QUALIFIED_COMMON_BASELINE` rather than substituting a non-equivalent task.

## Reproduction

Install the recorded dependencies with:

```powershell
python -m pip install -r requirements.txt
```

Run the operation-graph boundary tests:

```powershell
python r2_update/code/test_operation_graph_certificate.py
```

Regenerate the E4 same-one-norm audit from the compact public inputs without
solving a linear system:

```powershell
python r2_update/code/compute_fe_same_norm_audit.py --output-dir e4_replay
```

The accepted R2 end-to-end replay has SHA-256
`40C02DEC345DD62C4727D3137C0FC0DC1FF99BD3BFEB30CB059C2C436432A323`.
See `r2_update/README.md` and the protocol files for the remaining replay inputs
and result interpretation.

## Public locations

- Version 1.1.0 DOI: <https://doi.org/10.5281/zenodo.22258451>
- All-versions DOI: <https://doi.org/10.5281/zenodo.21906945>
- GitHub: <https://github.com/yqma7980/sparse-verified-response-error-bounds>
- Related Paper 2 source record: <https://doi.org/10.5281/zenodo.21870862>

## Confidentiality boundary

No manuscript, cover letter, reviewer or editor correspondence, author
photograph, email address, Abaqus executable, UEL source, solver-state history,
engineering project data, production mesh, material database, or local machine
path is included. The M8/M16 material consists only of non-confidential archived
linear-algebra response vectors and compact high-precision derivatives.

## License

Source code is released under the MIT License (`LICENSE-CODE`). Data,
documentation, and metadata are released under CC BY 4.0 (`LICENSE-DATA`).
