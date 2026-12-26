"""
V2.1 Publication-Grade Vector Figure Generator for M-2026-007 (BIT Numerical Mathematics)
=========================================================================================
Generates Fig1.pdf - Fig5.pdf strictly from V2.1 C-Arb JSON results:
  - Pure Times New Roman + STIX math, pdf.fonttype=42, min_pt >= 7.0 across ALL glyphs
    (including subscripts/superscripts!)
  - Four closed spines (#1E293B, lw=0.8), inward ticks on all 4 sides
  - Zero arrow-box overlap (`pad=0.0`, `shrinkA=3.5, shrinkB=3.5`), zero text occlusion
"""
from __future__ import annotations

import json
from pathlib import Path

import fitz
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

BIT_ROOT = Path(__file__).resolve().parent.parent
RES = BIT_ROOT / "results"
SRC = BIT_ROOT / "source"
FIGS = BIT_ROOT / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

BLUE, TEAL, ORANGE, RED, PURPLE = "#1D4E78", "#0F766E", "#C26D10", "#B9382C", "#6D28D9"
SLATE, GRAY = "#1E293B", "#52606D"
LIGHT_BLUE, LIGHT_TEAL, LIGHT_ORANGE, LIGHT_RED, LIGHT_GRAY = (
    "#EBF2F7", "#E6F4F1", "#FDF2E6", "#FCEAE8", "#F3F5F7"
)


def apply_style() -> None:
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times"],
        "mathtext.fontset": "stix",
        "font.size": 10.2,
        "axes.titlesize": 10.5,
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.6,
        "ytick.labelsize": 10.2,
        "legend.fontsize": 8.6,
        "axes.linewidth": 0.8,
        "axes.edgecolor": SLATE,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.size": 3.4,
        "ytick.major.size": 3.4,
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "xtick.top": True,
        "ytick.right": True,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    })


def close_box_axes(ax, suppress_minor_x: bool = True, suppress_minor_y: bool = True) -> None:
    for s in ("top", "right", "bottom", "left"):
        ax.spines[s].set_visible(True)
        ax.spines[s].set_color(SLATE)
        ax.spines[s].set_linewidth(0.8)
    ax.tick_params(which="major", direction="in", top=True, right=True, length=3.4, width=0.75)
    ax.tick_params(which="minor", direction="in", top=True, right=True, length=1.8, width=0.55)
    if suppress_minor_x:
        ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    if suppress_minor_y:
        ax.yaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax.grid(True, which="major", linestyle=":", linewidth=0.55, alpha=0.35, color=GRAY)


def save_fig(fig, name: str, pad: float = 0.18) -> None:
    fig.savefig(SRC / f"{name}.pdf", bbox_inches="tight", pad_inches=pad)
    fig.savefig(FIGS / f"{name}.pdf", bbox_inches="tight", pad_inches=pad)
    fig.savefig(FIGS / f"{name}.png", dpi=220, bbox_inches="tight", pad_inches=pad)
    plt.close(fig)


def draw_box(ax, x, y, w, h, title, subtitle="", fc=LIGHT_GRAY, ec=BLUE, title_color=SLATE,
             title_size=9.5, sub_size=9.2, lw=1.1):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.0,rounding_size=0.02",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2
    )
    ax.add_patch(box)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color=title_color, zorder=3)
        ax.text(x + w / 2, y + h * 0.27, subtitle, ha="center", va="center",
                fontsize=sub_size, color=SLATE, zorder=3)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color=title_color, zorder=3)


def draw_arrow(ax, p1, p2, color=SLATE, ls="-", lw=1.15):
    arr = FancyArrowPatch(
        p1, p2,
        arrowstyle="-|>,head_length=4.5,head_width=2.6",
        color=color, linestyle=ls, linewidth=lw,
        shrinkA=3.5, shrinkB=3.5, zorder=4
    )
    ax.add_patch(arr)


def make_fig1() -> None:
    fig, ax = plt.subplots(figsize=(7.1, 2.75))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    draw_box(ax, 0.01, 0.34, 0.24, 0.36, "Specified response\ntarget",
             "operator + route + norm", fc=LIGHT_GRAY, ec=SLATE, title_size=9.3, sub_size=8.6)
    draw_box(ax, 0.31, 0.60, 0.27, 0.34, "Full-operator bound",
             "equilibrated factor majorant", fc=LIGHT_BLUE, ec=BLUE, title_size=9.3, sub_size=8.5)
    draw_box(ax, 0.31, 0.08, 0.27, 0.40, "Least field-block\nenvelope",
             r"$y^{\#} = (I - \bar{\Gamma})^{-1}\bar{\alpha}$", fc=LIGHT_ORANGE, ec=ORANGE,
             title_size=9.3, sub_size=10.8)
    draw_box(ax, 0.65, 0.56, 0.34, 0.36, "Target-matched result",
             "min. of valid matching\nbounds", fc=LIGHT_TEAL, ec=TEAL, title_size=9.3, sub_size=8.6)
    draw_box(ax, 0.65, 0.08, 0.34, 0.30, "INCONCLUSIVE",
             "no valid bound (fail-closed)", fc=LIGHT_RED, ec=RED, title_color=RED,
             title_size=9.3, sub_size=8.6)

    draw_arrow(ax, (0.25, 0.56), (0.31, 0.74), color=BLUE)
    draw_arrow(ax, (0.25, 0.44), (0.31, 0.28), color=ORANGE, ls="--")
    draw_arrow(ax, (0.58, 0.76), (0.65, 0.76), color=TEAL)
    draw_arrow(ax, (0.58, 0.28), (0.65, 0.65), color=ORANGE, ls="--")
    draw_arrow(ax, (0.82, 0.56), (0.82, 0.38), color=RED, ls=":")
    ax.text(0.835, 0.47, "unmet\nprerequisite", ha="left", va="center", fontsize=8.4, color=RED)
    save_fig(fig, "Fig1")


def make_fig2() -> None:
    fig, ax = plt.subplots(figsize=(7.1, 2.7))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    draw_box(ax, 0.01, 0.56, 0.25, 0.35, "Sparse operator",
             r"$A \in \mathbb{R}^{n\times n}$", fc=LIGHT_GRAY, ec=SLATE,
             title_size=9.4, sub_size=11.4)
    draw_box(ax, 0.34, 0.56, 0.27, 0.35, "Ruiz equilibration",
             r"$S_r, S_c$ & sparse LU", fc=LIGHT_BLUE, ec=BLUE, title_size=9.4, sub_size=11.0)
    draw_box(ax, 0.69, 0.56, 0.30, 0.35, "Strip factor defect",
             "and triangular majorants", fc=LIGHT_BLUE, ec=BLUE, title_size=9.4, sub_size=8.8)
    draw_box(ax, 0.11, 0.08, 0.36, 0.33, "Verified inverse majorant",
             r"$\beta_A \geq \Vert A^{-1} \Vert_1$",
             fc=LIGHT_TEAL, ec=TEAL, title_size=9.4, sub_size=11.4)
    draw_box(ax, 0.55, 0.08, 0.42, 0.33, "Residual-corrected actions",
             "route DAG & block coupling", fc=LIGHT_TEAL, ec=TEAL,
             title_size=9.4, sub_size=9.0)

    draw_arrow(ax, (0.26, 0.73), (0.34, 0.73), color=SLATE)
    draw_arrow(ax, (0.61, 0.73), (0.69, 0.73), color=BLUE)
    ax.plot([0.84, 0.84, 0.29], [0.545, 0.48, 0.48], color=BLUE, lw=1.15, zorder=3)
    draw_arrow(ax, (0.29, 0.485), (0.29, 0.41), color=BLUE)
    draw_arrow(ax, (0.47, 0.245), (0.55, 0.245), color=TEAL)
    save_fig(fig, "Fig2")


def make_fig3(res_2d: list[dict], res_3d: list[dict]) -> None:
    """2D & 3D Coupled PDE Fill-In & Compiled C-Arb Strip Wall Time (9/9 Completed)."""
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 3.45), gridspec_kw={"wspace": 0.33})

    n2 = [r["n"] for r in res_2d]
    f2 = [r["fill_ratio"] for r in res_2d]
    n3 = [r["n"] for r in res_3d]
    f3 = [r["fill_ratio"] for r in res_3d]

    axes[0].plot(n2, f2, marker="o", ls="-", color=BLUE, lw=1.6, ms=5.8, label="2D coupled PDE")
    axes[0].plot(n3, f3, marker="s", ls="--", color=ORANGE, markerfacecolor="white",
                 markeredgewidth=1.4, lw=1.6, ms=6.0, label="3D coupled PDE")
    axes[0].set_xscale("log", base=2)
    axes[0].set_ylim(2.0, 20.5)
    axes[0].set_xticks([128, 256, 512, 1024, 2048, 4096])
    axes[0].set_xticklabels(["128", "256", "512", "1024", "2048", "4096"], fontsize=9.0)
    axes[0].set_xlabel("Matrix dimension $n$", fontsize=10.5)
    axes[0].set_ylabel("SuperLU fill ratio", fontsize=10.5)
    axes[0].legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.94,
                   edgecolor="#CBD5E1", fontsize=8.8)
    close_box_axes(axes[0])
    axes[0].text(0.5, -0.25, "(a) Sparse factorization fill-in", transform=axes[0].transAxes,
                 ha="center", va="top", fontsize=9.8, fontweight="bold", color=SLATE)

    w2_full = [r["full_wall_s"] for r in res_2d]
    w2_blk = [r["blk_sp_wall_s"] for r in res_2d]
    w3_full = [r["full_wall_s"] for r in res_3d]
    w3_blk = [r["blk_sp_wall_s"] for r in res_3d]

    axes[1].plot(n2, w2_full, marker="o", ls="-", color=BLUE, lw=1.6, ms=5.6, label="2D full operator")
    axes[1].plot(n2, w2_blk, marker="D", ls="-.", color=TEAL, lw=1.6, ms=5.2, label="2D least-env. block")
    axes[1].plot(n3, w3_full, marker="s", ls="--", color=ORANGE, markerfacecolor="white",
                 markeredgewidth=1.3, lw=1.5, ms=5.6, label="3D full operator")
    axes[1].plot(n3, w3_blk, marker="^", ls=":", color=PURPLE, lw=1.6, ms=5.6, label="3D least-env. block")

    axes[1].set_xscale("log", base=2)
    axes[1].set_yscale("log")
    axes[1].set_xticks([128, 256, 512, 1024, 2048, 4096])
    axes[1].set_xticklabels(["128", "256", "512", "1024", "2048", "4096"], fontsize=9.0)
    axes[1].set_ylim(0.015, 25.0)
    axes[1].yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    axes[1].set_xlabel("Matrix dimension $n$", fontsize=10.5)
    axes[1].set_ylabel("C-Arb verification time (s)", fontsize=10.5)
    axes[1].legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.94,
                   edgecolor="#CBD5E1", fontsize=8.4)
    close_box_axes(axes[1])
    axes[1].text(0.5, -0.25, "(b) Compiled C-Arb strip verification time", transform=axes[1].transAxes,
                 ha="center", va="top", fontsize=9.8, fontweight="bold", color=SLATE)
    fig.subplots_adjust(bottom=0.24, top=0.94)
    save_fig(fig, "Fig3", pad=0.20)


def make_fig4(res_2d: list[dict], res_3d: list[dict], res_h2: list[dict]) -> None:
    """
    Panel (a): All 9 reference-verified 2D (n=128..4050) & 3D (n=432..2000) direct-route effectivities!
    Panel (b): Mesh-refined h^{-2}-scaled elliptic PDE contraction (split-norm blow-up vs RC stability).
    """
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 3.45), gridspec_kw={"wspace": 0.34})

    # Panel (a): All 2D & 3D verified grids
    n2 = [r["n"] for r in res_2d]
    n2_un = [r["n"] for r in res_2d if r["eff_unscaled_dir"] is not None]
    e2_un = [r["eff_unscaled_dir"] for r in res_2d if r["eff_unscaled_dir"] is not None]
    e2_eq = [r["eff_eq_const_dir"] for r in res_2d]
    e2_le_sp = [r["eff_le_sp_dir"] for r in res_2d]
    n2_rc = [r["n"] for r in res_2d if r["eff_le_rc_dir"] is not None]
    e2_rc = [r["eff_le_rc_dir"] for r in res_2d if r["eff_le_rc_dir"] is not None]

    n3 = [r["n"] for r in res_3d]
    e3_eq = [r["eff_eq_const_dir"] for r in res_3d]
    e3_le_sp = [r["eff_le_sp_dir"] for r in res_3d]

    axes[0].plot(n2_un, e2_un, marker="^", ls=":", color=RED, lw=1.5, ms=5.6, label="2D unequil. const.")
    axes[0].plot(n2, e2_eq, marker="o", ls="-", color=BLUE, lw=1.6, ms=5.2, label="2D equil. const.")
    axes[0].plot(n3, e3_eq, marker="s", ls="--", color=ORANGE, markerfacecolor="white",
                 markeredgewidth=1.3, lw=1.4, ms=5.2, label="3D equil. const.")
    axes[0].plot(n2, e2_le_sp, marker="D", ls="-.", color=TEAL, lw=1.6, ms=5.0, label="2D LE-split block")
    axes[0].plot(n3, e3_le_sp, marker="v", ls="--", color=PURPLE, markerfacecolor="white",
                 markeredgewidth=1.3, lw=1.4, ms=5.2, label="3D LE-split block")
    axes[0].plot(n2_rc, e2_rc, marker="*", ls="-", color="#047857", lw=1.6, ms=6.8, label="2D LE-RC block")

    axes[0].set_xscale("log", base=2)
    axes[0].set_yscale("log")
    axes[0].set_xticks([128, 256, 512, 1024, 2048, 4096])
    axes[0].set_xticklabels(["128", "256", "512", "1024", "2048", "4096"], fontsize=9.0)
    axes[0].set_ylim(1.0, 1e13)
    axes[0].set_yticks([1e0, 1e3, 1e6, 1e9, 1e12])
    axes[0].tick_params(axis="y", labelsize=10.5)
    axes[0].set_xlabel("Matrix dimension $n$", fontsize=10.5)
    axes[0].set_ylabel("Direct effectivity $U_{\\mathrm{cert}} / e_1$", fontsize=10.8)
    axes[0].legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.94,
                   edgecolor="#CBD5E1", fontsize=7.9, ncol=1, labelspacing=0.25)
    close_box_axes(axes[0])
    axes[0].tick_params(axis="y", labelsize=10.5)
    axes[0].text(0.5, -0.25, "(a) 2D & 3D equilibration & block effectivity", transform=axes[0].transAxes,
                 ha="center", va="top", fontsize=10.3, fontweight="bold", color=SLATE)

    # Panel (b): Mesh-refined h^{-2}-scaled elliptic PDE spectral radius (Split vs RC)
    h2_2d = [r for r in res_h2 if r["family"] == "2D_h2_elliptic"]
    h2_3d = [r for r in res_h2 if r["family"] == "3D_h2_elliptic"]
    nh2 = [r["n"] for r in h2_2d]
    rho_sp_2d = [r["rho_split"] for r in h2_2d]
    rho_rc_2d = [r["rho_rc"] for r in h2_2d]
    nh3 = [r["n"] for r in h2_3d]
    rho_sp_3d = [r["rho_split"] for r in h2_3d]
    rho_rc_3d = [r["rho_rc"] for r in h2_3d]

    axes[1].plot(nh2, rho_sp_2d, marker="^", ls="--", color=RED, lw=1.6, ms=5.8, label="2D split-norm")
    axes[1].plot(nh3, rho_sp_3d, marker="s", ls=":", color=ORANGE, markerfacecolor="white",
                 markeredgewidth=1.4, lw=1.6, ms=5.8, label="3D split-norm")
    axes[1].plot(nh2, rho_rc_2d, marker="o", ls="-", color=TEAL, lw=1.7, ms=5.6, label="2D res.-corr. (RC)")
    axes[1].plot(nh3, rho_rc_3d, marker="D", ls="-.", color=BLUE, lw=1.7, ms=5.4, label="3D res.-corr. (RC)")
    axes[1].axhline(1.0, color=SLATE, ls="--", lw=1.1)
    axes[1].text(1980, 0.65, "contraction threshold $\\rho = 1$", ha="right", va="top",
                 fontsize=8.8, color=SLATE,
                 bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.92))

    axes[1].set_xscale("log", base=2)
    axes[1].set_yscale("log")
    axes[1].set_xticks([128, 256, 512, 1024, 2048])
    axes[1].set_xticklabels(["128", "256", "512", "1024", "2048"], fontsize=9.0)
    axes[1].set_ylim(0.012, 1500.0)
    axes[1].tick_params(axis="y", labelsize=10.5)
    axes[1].set_xlabel("Mesh-refined dimension $n$ ($h^{-2}$ elliptic)", fontsize=10.5)
    axes[1].set_ylabel("Comparison spectral radius $\\rho(\\bar{\\Gamma})$", fontsize=10.8)
    axes[1].legend(loc="upper left", frameon=True, facecolor="white",
                   framealpha=0.94, edgecolor="#CBD5E1", fontsize=8.3, labelspacing=0.25)
    close_box_axes(axes[1])
    axes[1].tick_params(axis="y", labelsize=10.5)
    axes[1].text(0.5, -0.25, "(b) Mesh-refined $h^{-2}$ elliptic contraction", transform=axes[1].transAxes,
                 ha="center", va="top", fontsize=10.3, fontweight="bold", color=SLATE)
    fig.subplots_adjust(bottom=0.24, top=0.94)
    save_fig(fig, "Fig4", pad=0.20)


def make_fig5(fe_rows: list[dict]) -> None:
    """M8/M16 Poromechanics FE Tangents: Split vs RC Spectral Radius & Effectivity Collapse."""
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 3.72), gridspec_kw={"wspace": 0.34})

    m8_u = next(r for r in fe_rows if r["system"] == "M8" and not r["equilibrated"])
    m16_u = next(r for r in fe_rows if r["system"] == "M16" and not r["equilibrated"])

    # Panel (a): Spectral radius rho(Gamma_bar) across 2-block split, 3-field split, and 3-field RC!
    g_labels = ["2-block split\n(u+p, S)", "3-field split\n(u, p, S)", "3-field RC\n(u, p, S)"]
    xg = np.arange(3)
    w = 0.34
    rho_m8 = [m8_u["rho_2blk_up_s_split"], m8_u["rho_3fld_split"], m8_u["rho_3fld_rc"]]
    rho_m16 = [m16_u["rho_2blk_up_s_split"], m16_u["rho_3fld_split"], m16_u["rho_3fld_rc"]]

    axes[0].bar(xg - w / 2, rho_m8, width=w, color=LIGHT_TEAL, edgecolor=TEAL, lw=1.0, label="M8 ($n=196$)")
    axes[0].bar(xg + w / 2, rho_m16, width=w, color=LIGHT_RED, edgecolor=RED, lw=1.0, hatch="///", label="M16 ($n=900$)")
    axes[0].axhline(1.0, color=SLATE, ls="--", lw=1.1)
    axes[0].text(2.44, 1.38, "threshold $\\rho = 1$", ha="right", va="bottom", fontsize=8.8, color=SLATE,
                 bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.92))
    axes[0].set_yscale("log")
    axes[0].set_xticks(xg)
    axes[0].set_xticklabels(g_labels, fontsize=9.0)
    axes[0].set_ylabel("Comparison spectral radius $\\rho(\\bar{\\Gamma})$", fontsize=10.8)
    axes[0].set_ylim(5e-3, 1e5)
    axes[0].tick_params(axis="y", labelsize=10.5)
    axes[0].legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.94,
                   edgecolor="#CBD5E1", fontsize=9.0)
    close_box_axes(axes[0])
    axes[0].tick_params(axis="y", labelsize=10.5)
    axes[0].text(0.5, -0.23, "(a) FE block contraction breakthrough", transform=axes[0].transAxes,
                 ha="center", va="top", fontsize=9.8, fontweight="bold", color=SLATE)

    # Panel (b): M8 & M16 certified effectivities (Global vs PV-RC vs LE-RC!)
    labels = ["M8\nDirect", "M8\nResp.", "M16\nDirect", "M16\nResp."]
    x = np.arange(4)
    wb = 0.25
    v_glob = [m8_u["eff_glob_dir"], m8_u["eff_glob_resp_split"], m16_u["eff_glob_dir"], m16_u["eff_glob_resp_split"]]
    v_pv_rc = [
        m8_u["U_blk_pv_dir"] / m8_u["e_dir"],
        m8_u["U_blk_pv_resp"] / m8_u["e_resp"],
        m16_u["U_blk_pv_dir"] / m16_u["e_dir"],
        m16_u["U_blk_pv_resp"] / m16_u["e_resp"],
    ]
    v_le_rc = [m8_u["eff_blk_rc_dir"], m8_u["eff_blk_rc_resp"], m16_u["eff_blk_rc_dir"], m16_u["eff_blk_rc_resp"]]

    axes[1].bar(x - wb, v_glob, width=wb, color=LIGHT_BLUE, edgecolor=BLUE, lw=0.95, hatch="///", label="Global ($S=I$)")
    axes[1].bar(x, v_pv_rc, width=wb, color=LIGHT_ORANGE, edgecolor=ORANGE, lw=0.95, label="PV-RC block")
    axes[1].bar(x + wb, v_le_rc, width=wb, color=LIGHT_TEAL, edgecolor=TEAL, lw=1.05, label="LE-RC block")
    axes[1].set_yscale("log")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=9.0)
    axes[1].set_ylabel("Certified effectivity $U_{\\mathrm{cert}} / e_1$", fontsize=10.8)
    axes[1].set_ylim(1.0, 1e13)
    axes[1].set_yticks([1e0, 1e3, 1e6, 1e9, 1e12])
    axes[1].tick_params(axis="y", labelsize=10.5)
    axes[1].legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.94,
                   edgecolor="#CBD5E1", fontsize=8.8)
    close_box_axes(axes[1])
    axes[1].tick_params(axis="y", labelsize=10.5)
    axes[1].text(0.5, -0.23, "(b) FE effectivity collapse via LE-RC", transform=axes[1].transAxes,
                 ha="center", va="top", fontsize=9.8, fontweight="bold", color=SLATE)
    fig.subplots_adjust(bottom=0.26, top=0.94)
    save_fig(fig, "Fig5", pad=0.24)


def audit_all_pdfs() -> None:
    print("\n=== PyMuPDF Automated Vector & Font Audit (paper-figure-standards.md) ===")
    all_ok = True
    for idx in range(1, 6):
        pdf_p = SRC / f"Fig{idx}.pdf"
        doc = fitz.open(pdf_p)
        page = doc[0]
        w_mm = page.rect.width * 25.4 / 72.0
        h_mm = page.rect.height * 25.4 / 72.0
        fonts = [f[3] for f in page.get_fonts()]
        ftypes = [f[1] for f in page.get_fonts()]
        rasters = len(page.get_images())
        type3 = sum(1 for t in ftypes if "Type3" in t)
        bad_fonts = [f for f in fonts if ("TimesNewRoman" not in f and "STIX" not in f)]
        sizes = []
        for b in page.get_text("dict")["blocks"]:
            for ln in b.get("lines", []):
                for spn in ln.get("spans", []):
                    if spn["text"].strip():
                        sizes.append((spn["size"], spn["text"]))
        min_pt, min_txt = min(sizes, key=lambda x: x[0])
        ok = (not bad_fonts) and (min_pt >= 7.0) and (rasters == 0) and (type3 == 0) and (w_mm <= 190.0)
        all_ok = all_ok and ok
        print(
            f"  Fig{idx}.pdf: {w_mm:.1f}x{h_mm:.1f} mm | min_pt={min_pt:.2f} ({ascii(min_txt)}) | "
            f"rasters={rasters} | type3={type3} | bad_fonts={bad_fonts} | PASS={ok}"
        )
    assert all_ok, "One or more figures failed PyMuPDF hard gate!"
    print("ALL 5 VECTOR FIGURES PASSED PYMUPDF HARD GATE (min_pt >= 7.0, Type3=0, raster=0)!")


def main() -> None:
    apply_style()
    fe_rows = json.loads((RES / "m8_m16_bit_results.json").read_text(encoding="utf-8"))
    res_2d = json.loads((RES / "coupled_2d_ladder_bit.json").read_text(encoding="utf-8"))
    res_3d = json.loads((RES / "coupled_3d_ladder_bit.json").read_text(encoding="utf-8"))
    res_h2 = json.loads((RES / "coupled_h2_elliptic_bit.json").read_text(encoding="utf-8"))

    make_fig1()
    make_fig2()
    make_fig3(res_2d, res_3d)
    make_fig4(res_2d, res_3d, res_h2)
    make_fig5(fe_rows)
    audit_all_pdfs()


if __name__ == "__main__":
    main()
