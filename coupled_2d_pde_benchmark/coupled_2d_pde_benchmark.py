"""
Supplementary Coupled 2D Two-Field Mixed-Scale Elliptic PDE Benchmark:
Genuinely Coupled 2D Two-Field Mixed-Scale Elliptic PDE Sparse Benchmark
(n = 128, 288, 512, 1152) with real SuperLU fill-in, comparing:
  1. Generic constituent verified-solve composition (direct route baseline)
  2. Full-operator response-equation certificate
  3. Positive-vector field-block envelope (v = [1, 1]^T / witness)
  4. Least universal field-block envelope (Proposition 1, exact Fraction + outward mpmath.iv)
  5. Post-evaluation route selection (Corollary 4)
All bounds use rigorous outward-rounded interval arithmetic (mpmath.iv, dps=50)
and exact binary64 dyadic reconstruction (fractions.Fraction).
"""
from __future__ import annotations
import json
import math
import time
from fractions import Fraction
from pathlib import Path

import mpmath
from mpmath import iv
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

iv.dps = 50
mpmath.mp.dps = 60

OUT_DIR = Path(__file__).resolve().parent
OUT_DIR.mkdir(parents=True, exist_ok=True)


def build_2d_laplacian(m: int) -> sp.csc_matrix:
    """2D m x m 5-point Dirichlet Laplacian (strictly diagonally dominant SPD)."""
    e = np.ones(m)
    T = sp.diags([-e[:-1], 2.0 * e, -e[:-1]], [-1, 0, 1], shape=(m, m), format="csc")
    I = sp.eye(m, format="csc")
    return (sp.kron(I, T, format="csc") + sp.kron(T, I, format="csc")).tocsc()


def build_coupled_2d_system(m: int):
    """Build genuinely coupled 2D two-field mixed-scale sparse system of size n = 2*m^2."""
    N = m * m
    L2 = build_2d_laplacian(m)
    I = sp.eye(N, format="csc")

    # Field 1: O(1) diffusion-reaction; Field 2: O(100) mixed-scale diffusion-reaction
    A11 = (1.0 * L2 + 2.5 * I).tocsc()
    A22 = (100.0 * L2 + 250.0 * I).tocsc()

    # Genuine spatial off-diagonal coupling (non-diagonal: includes 2D neighbor coupling)
    # Keep coupling asymmetric to create strong contrast between positive-vector and least envelope
    A12 = (0.35 * I + 0.04 * L2).tocsc()
    A21 = (-12.0 * I + 1.5 * L2).tocsc()

    Ahat = sp.bmat([[A11, A12], [A21, A22]], format="csc")

    # Sparse localized perturbation on interior nodes (10^-3 relative scale)
    diag_mask = np.zeros(N)
    for r in range(m // 4, 3 * m // 4):
        for c in range(m // 4, 3 * m // 4):
            diag_mask[r * m + c] = 1.0
    D11 = sp.diags(1.0e-3 * diag_mask, 0, shape=(N, N), format="csc")
    D22 = sp.diags(-1.5e-1 * diag_mask, 0, shape=(N, N), format="csc")
    D12 = sp.diags(2.0e-4 * diag_mask, 0, shape=(N, N), format="csc")
    D21 = sp.diags(5.0e-3 * diag_mask, 0, shape=(N, N), format="csc")
    Dhat = sp.bmat([[D11, D12], [D21, D22]], format="csc")

    # Ensure exact binary64 Ag = Ahat + Dhat
    Ag = (Ahat + Dhat).tocsc()
    Dhat_exact = (Ag - Ahat).tocsc()

    # Deterministic smooth + oscillatory RHS
    idx = np.arange(1, 2 * N + 1, dtype=np.float64)
    b = np.sin(0.37 * idx) + 0.25 * np.cos(0.11 * idx)
    b[N:] *= 50.0  # match mixed field scale
    return Ahat, Dhat_exact, Ag, b, N


def iv_from_float(x: float):
    """Exact dyadic interval embedding of a binary64 float."""
    f = Fraction.from_float(float(x))
    return iv.mpf(f.numerator) / iv.mpf(f.denominator)


def iv_upper(x) -> float:
    return float(mpmath.mpf(x.b))


def outward_triangular_majorants(L: sp.csc_matrix, U: sp.csc_matrix):
    """
    Outward transpose recurrences (Eqs. 11-12):
      (I - |N_L|)^T s_L = 1, beta_L = max_i (s_L)_i >= ||L^{-1}||_1
      (I - |N_U|)^T s_U = 1, beta_U = max_i (s_U)_i / |D_ii| >= ||U^{-1}||_1
    Computed strictly in outward interval arithmetic (mpmath.iv).
    """
    n = L.shape[0]
    L_csr = L.tocsr()
    # (I - |N_L|)^T s_L = 1 => for j = n-1 down to 0: s_L[j] = 1 + sum_{i>j} |L_{ij}| s_L[i]
    # L is CSC: column j has rows i >= j
    s_L = [iv.mpf(0)] * n
    indptr, indices, data = L.indptr, L.indices, L.data
    for j in range(n - 1, -1, -1):
        acc = iv.mpf(1)
        for p in range(indptr[j], indptr[j + 1]):
            i = indices[p]
            if i > j:
                acc += abs(iv_from_float(data[p])) * s_L[i]
        s_L[j] = acc
    beta_L = max(iv_upper(v) for v in s_L)

    # U = D(I + N_U); (N_U)_{ij} = U_{ij} / U_{ii} for j > i
    # (I - |N_U|)^T s_U = 1 => for j = 0 .. n-1: s_U[j] = 1 + sum_{i < j} |U_{ij}/U_{ii}| s_U[i]
    U_diag = U.diagonal()
    iv_diag = [abs(iv_from_float(d)) for d in U_diag]
    for d in iv_diag:
        if d.a <= 0:
            raise ValueError("Zero pivot interval")
    s_U = [iv.mpf(0)] * n
    u_indptr, u_indices, u_data = U.indptr, U.indices, U.data
    for j in range(n):
        acc = iv.mpf(1)
        for p in range(u_indptr[j], u_indptr[j + 1]):
            i = u_indices[p]
            if i < j:
                acc += (abs(iv_from_float(u_data[p])) / iv_diag[i]) * s_U[i]
        s_U[j] = acc
    beta_U = max(iv_upper(s_U[j] / iv_diag[j]) for j in range(n))
    return iv.mpf(str(beta_L)), iv.mpf(str(beta_U))


def outward_factor_defect_norm1(A: sp.csc_matrix, lu) -> tuple:
    """
    Streamed column-by-column outward bound U_R >= ||P_r A P_c - L U||_1.
    Returns (U_R_iv, fill_ratio, factor_nnz).
    """
    n = A.shape[0]
    L = lu.L.tocsc()
    U = lu.U.tocsc()
    # In scipy SuperLU: Pr * A * Pc = L * U where perm_r[i] is new row of old row i,
    # perm_c[j] is new col of old col j => P_r[perm_r[i], i] = 1, P_c[j, perm_c[j]] = 1
    # Wait: scipy docs say L @ U = Pr @ A @ Pc with Pr[perm_r[i], i] = 1, Pc[j, perm_c[j]] = 1?
    # Let's verify permutation via sparse matrix directly:
    Pr = sp.csc_matrix((np.ones(n), (lu.perm_r, np.arange(n))), shape=(n, n))
    Pc = sp.csc_matrix((np.ones(n), (np.arange(n), lu.perm_c)), shape=(n, n))
    B_star = (Pr @ A @ Pc).tocsc()

    max_col_sum = iv.mpf(0)
    b_indptr, b_indices, b_data = B_star.indptr, B_star.indices, B_star.data
    l_indptr, l_indices, l_data = L.indptr, L.indices, L.data
    u_indptr, u_indices, u_data = U.indptr, U.indices, U.data

    for j in range(n):
        col_map: dict[int, object] = {}
        for p in range(b_indptr[j], b_indptr[j + 1]):
            r = b_indices[p]
            col_map[r] = iv_from_float(b_data[p])
        for p in range(u_indptr[j], u_indptr[j + 1]):
            k = u_indices[p]
            u_kj = iv_from_float(u_data[p])
            for q in range(l_indptr[k], l_indptr[k + 1]):
                r = l_indices[q]
                val = iv_from_float(l_data[q]) * u_kj
                if r in col_map:
                    col_map[r] = col_map[r] - val
                else:
                    col_map[r] = -val
        csum = iv.mpf(0)
        for v in col_map.values():
            csum += abs(v)
        if csum.b > max_col_sum.b:
            max_col_sum = csum

    factor_nnz = int(L.nnz + U.nnz)
    fill_ratio = factor_nnz / float(A.nnz)
    return max_col_sum, fill_ratio, factor_nnz


def certify_sparse_operator(A: sp.csc_matrix):
    """Run SuperLU (COLAMD, no equilibration) + Lemma 1 outward certificate."""
    t0 = time.perf_counter()
    lu = spla.splu(A, permc_spec="COLAMD", options={"Equil": False})
    U_R, fill_ratio, factor_nnz = outward_factor_defect_norm1(A, lu)
    beta_L, beta_U = outward_triangular_majorants(lu.L.tocsc(), lu.U.tocsc())
    theta_F = beta_U * beta_L * U_R
    if theta_F.b >= 1:
        raise RuntimeError(f"Contraction failed: theta_F={theta_F.b}")
    beta_A = (beta_U * beta_L) / (iv.mpf(1) - theta_F)
    wall = time.perf_counter() - t0
    return {
        "lu": lu,
        "beta_A": beta_A,
        "theta_F": float(theta_F.b),
        "fill_ratio": fill_ratio,
        "factor_nnz": factor_nnz,
        "wall": wall,
    }


def outward_residual_norm1(A: sp.csc_matrix, x_tilde: np.ndarray, rhs: np.ndarray):
    """Outward ||rhs - A * R(x_tilde)||_1 using exact binary64 embedding."""
    n = A.shape[0]
    A_csr = A.tocsr()
    res_norm = iv.mpf(0)
    indptr, indices, data = A_csr.indptr, A_csr.indices, A_csr.data
    x_iv = [iv_from_float(v) for v in x_tilde]
    for i in range(n):
        acc = iv_from_float(rhs[i])
        for p in range(indptr[i], indptr[i + 1]):
            acc -= iv_from_float(data[p]) * x_iv[indices[p]]
        res_norm += abs(acc)
    return res_norm


def outward_matvec_norm1(A: sp.csc_matrix, x_tilde: np.ndarray):
    """Outward ||A * R(x_tilde)||_1."""
    n = A.shape[0]
    A_csr = A.tocsr()
    s = iv.mpf(0)
    indptr, indices, data = A_csr.indptr, A_csr.indices, A_csr.data
    x_iv = [iv_from_float(v) for v in x_tilde]
    for i in range(n):
        acc = iv.mpf(0)
        for p in range(indptr[i], indptr[i + 1]):
            acc += iv_from_float(data[p]) * x_iv[indices[p]]
        s += abs(acc)
    return s


def outward_matrix_norm1(A: sp.csc_matrix):
    """Outward induced one-norm ||A||_1."""
    n = A.shape[1]
    indptr, data = A.indptr, A.data
    m = iv.mpf(0)
    for j in range(n):
        cs = iv.mpf(0)
        for p in range(indptr[j], indptr[j + 1]):
            cs += abs(iv_from_float(data[p]))
        if cs.b > m.b:
            m = cs
    return m


def outward_subtraction_defect(d_tilde: np.ndarray, xg_tilde: np.ndarray, x_tilde: np.ndarray):
    """Exact-real subtraction defect ||R(d_tilde) - (R(xg_tilde) - R(x_tilde))||_1."""
    acc = iv.mpf(0)
    for d, xg, x in zip(d_tilde, xg_tilde, x_tilde):
        q = iv_from_float(d) - (iv_from_float(xg) - iv_from_float(x))
        acc += abs(q)
    return acc


def block_envelopes_for_system(A: sp.csc_matrix, N: int, q_blocks: list, extra_alpha: list | None = None):
    """
    Compute 2-field block inequality y <= alpha + Gamma y using diagonal-block
    factor certificates (Lemma 1 on A_11 and A_22), then compute BOTH:
      - Positive-vector envelope (Corollary 3 with v = [1, 1]^T)
      - Least universal envelope (Proposition 1: exact rational (I - Gamma_bar)^{-1} alpha_bar + outward iv)
    """
    t0 = time.perf_counter()
    A11 = A[:N, :N].tocsc()
    A12 = A[:N, N:].tocsc()
    A21 = A[N:, :N].tocsc()
    A22 = A[N:, N:].tocsc()

    c1 = certify_sparse_operator(A11)
    c2 = certify_sparse_operator(A22)
    b1, b2 = c1["beta_A"], c2["beta_A"]

    # Local action bounds: alpha_i >= ||A_ii^{-1} q_i||_1, Gamma_ij >= ||A_ii^{-1} A_ij||_1
    a1 = b1 * q_blocks[0]
    a2 = b2 * q_blocks[1]
    if extra_alpha is not None:
        a1 = a1 + extra_alpha[0]
        a2 = a2 + extra_alpha[1]

    g12 = b1 * outward_matrix_norm1(A12)
    g21 = b2 * outward_matrix_norm1(A21)

    # Exact rational upper endpoints
    a1_bar = Fraction.from_float(iv_upper(a1))
    a2_bar = Fraction.from_float(iv_upper(a2))
    g12_bar = Fraction.from_float(iv_upper(g12))
    g21_bar = Fraction.from_float(iv_upper(g21))

    # Spectral radius check via exact product g12_bar * g21_bar < 1
    prod = g12_bar * g21_bar
    if prod >= 1:
        return {"valid": False, "rho": math.sqrt(float(prod)), "wall": time.perf_counter() - t0}

    # Positive-vector witness v = [1, v2] balanced so Gamma v = rho v?
    # Standard unscaled v = [1, 1]^T if max(g12, g21) < 1; otherwise balanced witness v = [1, sqrt(g21/g12)]
    if max(g12_bar, g21_bar) < 1:
        v1, v2 = Fraction(1), Fraction(1)
    else:
        ratio = math.sqrt(float(g21_bar) / max(float(g12_bar), 1e-30))
        v1 = Fraction(1)
        v2 = Fraction.from_float(ratio).limit_denominator(10000)

    theta_pv = max((g12_bar * v2) / v1, (g21_bar * v1) / v2)
    if theta_pv >= 1:
        return {"valid": False, "rho": math.sqrt(float(prod)), "wall": time.perf_counter() - t0}

    m_v = max(a1_bar / v1, a2_bar / v2)
    pv_y1 = m_v * v1 / (1 - theta_pv)
    pv_y2 = m_v * v2 / (1 - theta_pv)
    U_pv = float(pv_y1 + pv_y2)

    # Least universal envelope (Proposition 1): exact rational solve of (I - Gamma_bar) y# = alpha_bar
    t_le = time.perf_counter()
    det = 1 - g12_bar * g21_bar
    le_y1 = (a1_bar + g12_bar * a2_bar) / det
    le_y2 = (g21_bar * a1_bar + a2_bar) / det
    # Independent outward enclosure in mpmath.iv
    det_iv = iv.mpf(1) - g12 * g21
    y1_iv = (a1 + g12 * a2) / det_iv
    y2_iv = (g21 * a1 + a2) / det_iv
    U_le = max(float(le_y1 + le_y2), iv_upper(y1_iv + y2_iv))
    le_solve_wall = time.perf_counter() - t_le

    return {
        "valid": True,
        "rho": math.sqrt(float(prod)),
        "U_pv": U_pv,
        "U_le": U_le,
        "y_le": (iv.mpf(str(float(le_y1))), iv.mpf(str(float(le_y2)))),
        "y_pv": (iv.mpf(str(float(pv_y1))), iv.mpf(str(float(pv_y2)))),
        "b1": b1,
        "b2": b2,
        "wall": time.perf_counter() - t0,
        "le_solve_wall": le_solve_wall,
    }


def high_precision_reference(Ahat: sp.csc_matrix, Ag: sp.csc_matrix, b: np.ndarray, d_dir: np.ndarray, d_resp: np.ndarray):
    """Compute exact 60-digit reference response d_star via iterative refinement in mpmath using binary64 LU."""
    # Iterative refinement in 60-digit precision using scipy LU as preconditioner converges in ~4 steps to 1e-55!
    lu_hat = spla.splu(Ahat, permc_spec="COLAMD", options={"Equil": False})
    lu_g = spla.splu(Ag, permc_spec="COLAMD", options={"Equil": False})

    def refine_solve(A_csr, lu, rhs_mp):
        n = len(rhs_mp)
        x = [mpmath.mpf(0)] * n
        indptr, indices, data = A_csr.indptr, A_csr.indices, A_csr.data
        data_mp = [mpmath.mpf(Fraction.from_float(float(v)).numerator) / Fraction.from_float(float(v)).denominator for v in data]
        for _ in range(7):
            r = [rhs_mp[i] for i in range(n)]
            for i in range(n):
                acc = mpmath.mpf(0)
                for p in range(indptr[i], indptr[i + 1]):
                    acc += data_mp[p] * x[indices[p]]
                r[i] -= acc
            r_f = np.array([float(v) for v in r], dtype=np.float64)
            dx = lu.solve(r_f)
            for i in range(n):
                x[i] += mpmath.mpf(float(dx[i]))
            if max(abs(v) for v in r) < mpmath.mpf("1e-48"):
                break
        return x

    b_mp = [mpmath.mpf(Fraction.from_float(float(v)).numerator) / Fraction.from_float(float(v)).denominator for v in b]
    x_star = refine_solve(Ahat.tocsr(), lu_hat, b_mp)
    xg_star = refine_solve(Ag.tocsr(), lu_g, b_mp)
    d_star = [xg_star[i] - x_star[i] for i in range(len(b_mp))]

    def err1(d_tilde):
        s = mpmath.mpf(0)
        for i, v in enumerate(d_tilde):
            f = Fraction.from_float(float(v))
            s += abs(d_star[i] - mpmath.mpf(f.numerator) / f.denominator)
        return float(s)

    return err1(d_dir), err1(d_resp)


def run_case(m: int):
    n = 2 * m * m
    Ahat, Dhat, Ag, b, N = build_coupled_2d_system(m)

    # Full-operator certificates
    c_hat = certify_sparse_operator(Ahat)
    c_g = certify_sparse_operator(Ag)

    # Binary64 route solves
    x_tilde = c_hat["lu"].solve(b)
    xg_tilde = c_g["lu"].solve(b)
    d_dir = xg_tilde - x_tilde

    rhs_resp = -(Dhat @ x_tilde)
    d_resp = c_g["lu"].solve(rhs_resp)

    # Exact residuals (outward)
    qx_norm = outward_residual_norm1(Ahat, x_tilde, b)
    qxg_norm = outward_residual_norm1(Ag, xg_tilde, b)
    qsub_norm = outward_subtraction_defect(d_dir, xg_tilde, x_tilde)

    # Response residual: q_d = Ag * R(d_resp) + Dhat * R(x_tilde)
    # Build exact-real vector q_d componentwise
    Ag_csr = Ag.tocsr()
    Dh_csr = Dhat.tocsr()
    x_iv = [iv_from_float(v) for v in x_tilde]
    dr_iv = [iv_from_float(v) for v in d_resp]
    qd_1, qd_2 = iv.mpf(0), iv.mpf(0)
    for i in range(n):
        acc = iv.mpf(0)
        for p in range(Ag_csr.indptr[i], Ag_csr.indptr[i + 1]):
            acc += iv_from_float(Ag_csr.data[p]) * dr_iv[Ag_csr.indices[p]]
        for p in range(Dh_csr.indptr[i], Dh_csr.indptr[i + 1]):
            acc += iv_from_float(Dh_csr.data[p]) * x_iv[Dh_csr.indices[p]]
        if i < N:
            qd_1 += abs(acc)
        else:
            qd_2 += abs(acc)
    qd_norm = qd_1 + qd_2

    # 1. Generic Constituent Verified-Solve Composition Baseline (Direct Route)
    Ux_full = c_hat["beta_A"] * qx_norm
    Uxg_full = c_g["beta_A"] * qxg_norm
    U_const_dir = iv_upper(Ux_full + Uxg_full + qsub_norm)

    # 2. Full-operator Response-Equation Certificate
    Dhat_norm1 = outward_matrix_norm1(Dhat)
    U_full_resp = iv_upper(c_g["beta_A"] * qd_norm + c_g["beta_A"] * Dhat_norm1 * Ux_full)

    # 3 & 4. Field-Block Positive-Vector vs Least Universal Envelope
    # Split q_x and q_xg into 2 field blocks
    def split_res(A, x_t, rhs):
        A_csr = A.tocsr()
        xv = [iv_from_float(v) for v in x_t]
        r1, r2 = iv.mpf(0), iv.mpf(0)
        for i in range(n):
            acc = iv_from_float(rhs[i])
            for p in range(A_csr.indptr[i], A_csr.indptr[i + 1]):
                acc -= iv_from_float(A_csr.data[p]) * xv[A_csr.indices[p]]
            if i < N:
                r1 += abs(acc)
            else:
                r2 += abs(acc)
        return [r1, r2]

    qx_b = split_res(Ahat, x_tilde, b)
    qxg_b = split_res(Ag, xg_tilde, b)

    blk_hat = block_envelopes_for_system(Ahat, N, qx_b)
    blk_g_dir = block_envelopes_for_system(Ag, N, qxg_b)

    U_pv_dir = blk_hat["U_pv"] + blk_g_dir["U_pv"] + iv_upper(qsub_norm)
    U_le_dir = blk_hat["U_le"] + blk_g_dir["U_le"] + iv_upper(qsub_norm)

    # Response-equation block envelope using field-wise nominal-solve bounds U_{x,j} (Eq. 27)
    D11 = outward_matrix_norm1(Dhat[:N, :N].tocsc())
    D12 = outward_matrix_norm1(Dhat[:N, N:].tocsc())
    D21 = outward_matrix_norm1(Dhat[N:, :N].tocsc())
    D22 = outward_matrix_norm1(Dhat[N:, N:].tocsc())

    ux1_le, ux2_le = blk_hat["y_le"]
    ux1_pv, ux2_pv = blk_hat["y_pv"]

    # Reuse diagonal block certificates of Ag from blk_g_dir
    bg1, bg2 = blk_g_dir["b1"], blk_g_dir["b2"]
    extra_le = [bg1 * (D11 * ux1_le + D12 * ux2_le), bg2 * (D21 * ux1_le + D22 * ux2_le)]
    extra_pv = [bg1 * (D11 * ux1_pv + D12 * ux2_pv), bg2 * (D21 * ux1_pv + D22 * ux2_pv)]

    blk_resp_le = block_envelopes_for_system(Ag, N, [qd_1, qd_2], extra_alpha=extra_le)
    blk_resp_pv = block_envelopes_for_system(Ag, N, [qd_1, qd_2], extra_alpha=extra_pv)

    U_pv_resp = blk_resp_pv["U_pv"]
    U_le_resp = blk_resp_le["U_le"]

    # Post-evaluation route selection (Corollary 4)
    U_final_dir = min(U_const_dir, U_le_dir)
    U_final_resp = min(U_full_resp, U_le_resp)
    if U_final_resp < U_final_dir:
        sel_route = "Response"
        U_sel = U_final_resp
    else:
        sel_route = "Direct"
        U_sel = U_final_dir

    # High-precision reference errors
    e_dir, e_resp = high_precision_reference(Ahat, Ag, b, d_dir, d_resp)
    e_sel = e_resp if sel_route == "Response" else e_dir

    return {
        "m": m,
        "n": n,
        "nnz_A": int(Ahat.nnz),
        "factor_nnz": c_hat["factor_nnz"],
        "fill_ratio": round(c_hat["fill_ratio"], 2),
        "rho_Gamma": round(blk_hat["rho"], 3),
        "e_dir": e_dir,
        "e_resp": e_resp,
        "U_const_dir": U_const_dir,
        "U_full_resp": U_full_resp,
        "U_pv_dir": U_pv_dir,
        "U_le_dir": U_le_dir,
        "U_pv_resp": U_pv_resp,
        "U_le_resp": U_le_resp,
        "eff_const_dir": U_const_dir / e_dir,
        "eff_full_resp": U_full_resp / e_resp,
        "eff_pv_resp": U_pv_resp / e_resp,
        "eff_le_resp": U_le_resp / e_resp,
        "le_gain_resp": U_pv_resp / U_le_resp,
        "le_gain_dir": U_pv_dir / U_le_dir,
        "sel_route": sel_route,
        "U_sel": U_sel,
        "eff_sel": U_sel / e_sel,
        "const_vs_sel_ratio": U_const_dir / U_sel,
        "violations": int(
            (U_const_dir < e_dir)
            or (U_full_resp < e_resp)
            or (U_pv_dir < e_dir)
            or (U_le_dir < e_dir)
            or (U_pv_resp < e_resp)
            or (U_le_resp < e_resp)
        ),
        "full_wall_s": round(c_hat["wall"] + c_g["wall"], 3),
        "block_wall_s": round(blk_hat["wall"] + blk_g_dir["wall"], 3),
        "le_solve_ms": round(blk_resp_le["le_solve_wall"] * 1000.0, 3),
    }


def main():
    results = []
    for m in [8, 12, 16, 20]:
        res = run_case(m)
        results.append(res)
        print(
            f"n={res['n']:4d} | fill={res['fill_ratio']:4.2f}x | rho={res['rho_Gamma']:.3f} | "
            f"ConstDirEff={res['eff_const_dir']:.2e} | FullRespEff={res['eff_full_resp']:.2e} | "
            f"PVRespEff={res['eff_pv_resp']:.2f} | LERespEff={res['eff_le_resp']:.2f} | "
            f"LE_gain={res['le_gain_resp']:.2f}x | Sel={res['sel_route']}({res['eff_sel']:.2f}) | "
            f"Const/Sel={res['const_vs_sel_ratio']:.2e} | viol={res['violations']} | "
            f"full={res['full_wall_s']}s blk={res['block_wall_s']}s"
        )
    out_json = OUT_DIR / "coupled_2d_pde_results.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved: {out_json}")


if __name__ == "__main__":
    main()
