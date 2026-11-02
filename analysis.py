#%%
from __future__ import annotations

import os
from pathlib import Path
import math
import itertools

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import pearsonr, spearmanr
import statsmodels.api as sm

# ============================================================
# CONFIGURATION
# ============================================================
REFERENCE_FILE = "results_quickscan_reference.csv"
MC_FILE = "results_quickscan_mc.csv"
RESOURCES_FILE = "results_quickscan_resources.csv"

OUTDIR = Path("analysis_outputs")
FIGDIR = OUTDIR / "figures"
TABDIR = OUTDIR / "tables"
FIGDIR.mkdir(parents=True, exist_ok=True)
TABDIR.mkdir(parents=True, exist_ok=True)

# Style
BLUE = "#8fb9d8"
RED = "#e9a3a1"
DARK_BLUE = "#4c7ea7"
DARK_RED = "#b86d6b"
GREY = "#666666"
LIGHT_GREY = "#d0d0d0"
BOX_EDGE = "#5a5a5a"
SCATTER_BLUE = "#6f9dc1"
CMAP_REBOUND = LinearSegmentedColormap.from_list(
    "rebound_soft", ["#c7d8e6", "#9bbad1", "#6f8fa7", "#466279"]
)
PERCENTILE_COLORS = {
    "p2.5": "#b7c1c9",
    "median": "#8fa0ac",
    "p97.5": "#667b8c",
}
CONV_COLORS = ["#c7d2da", "#aebdc8", "#95a8b7", "#7d94a7", "#667f96"]

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 10,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

IND_ORDER = ["diet", "transport", "beef"]
ALL_ORDER = ["diet", "transport", "beef", "combined"]
EXT_ORDER = ["GHG", "Land", "Water", "Material"]
CHECKPOINTS = [1000, 5000, 10000, 25000, 50000]

DISPLAY = {
    "diet": "Vegetarian diet shift",
    "transport": "Shift air to rail",
    "beef": "Lower beef emissions",
    "combined": "Combined intervention",
    "GHG": "GHG footprint reduction potential (%)",
    "Land": "Land reduction potential (%)",
    "Water": "Water reduction potential (%)",
    "Material": "Material reduction potential (%)",
    "penetration": "Dietary penetration",
    "rebound_share": "Rebound share",
    "transport_Ry": "Air-travel reduction",
    "transport_reduction": "Air-travel reduction",
    "beef_reduction": "Beef GHG intensity reduction",
    "beef_Rs": "Beef GHG intensity reduction",
    "reduction_pct_rebound": "Reduction inc. rebound",
    "reduction_pct_no_rebound": "Reduction excl. rebound",
}

PARAMETERS = {
    "diet": ["penetration", "rebound_share"],
    "transport": ["transport_reduction", "rebound_share"],
    "beef": ["beef_reduction"],
    "combined": ["penetration", "rebound_share", "transport_reduction", "beef_reduction"],
}

# ============================================================
# HELPERS
# ============================================================
def print_section(title: str):
    print("\n" + "=" * 94)
    print(title)
    print("=" * 94)


def fmt(x, digits=5):
    if pd.isna(x):
        return "nan"
    return f"{x:.{digits}f}"


def save_png(fig, name: str):
    fig.savefig(FIGDIR / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


def load_inputs():
    ref = pd.read_csv(REFERENCE_FILE)
    mc = pd.read_csv(MC_FILE)
    res = pd.read_csv(RESOURCES_FILE)
    return ref, mc, res


def validate_inputs(ref: pd.DataFrame, mc: pd.DataFrame, res: pd.DataFrame):
    err_no = np.max(np.abs(mc["reduction_pct_no_rebound"] - 100 * (1 - mc["after_no_rebound"] / mc["baseline"])))
    err_rb = np.max(np.abs(mc["reduction_pct_rebound"] - 100 * (1 - mc["after_rebound"] / mc["baseline"])))
    runs = mc.groupby("intervention")["run_id"].nunique().to_dict()

    print_section("INPUT DATA VALIDATION")
    print(
        f"Rows: {len(mc):,}; iterations per intervention: {runs}; "
        f"max percentage calculation errors: {err_no:.2e}, {err_rb:.2e}"
    )
    print("Sampling and statistical estimates are descriptive, not confidence intervals for structural/model uncertainty.")


def get_mc_summary(mc: pd.DataFrame):
    rows = []
    for (intervention, extension), g in mc.groupby(["intervention", "extension"]):
        rows.append({
            "intervention": intervention,
            "extension": extension,
            "N": len(g),
            "baseline": g["baseline"].iloc[0],
            "mean_no": g["reduction_pct_no_rebound"].mean(),
            "mean_rb": g["reduction_pct_rebound"].mean(),
            "std_rb": g["reduction_pct_rebound"].std(ddof=1),
            "median_rb": g["reduction_pct_rebound"].median(),
            "p2_5_rb": g["reduction_pct_rebound"].quantile(0.025),
            "p97_5_rb": g["reduction_pct_rebound"].quantile(0.975),
            "p2_5_no": g["reduction_pct_no_rebound"].quantile(0.025),
            "p97_5_no": g["reduction_pct_no_rebound"].quantile(0.975),
        })
    out = pd.DataFrame(rows)
    out = out.set_index(["intervention", "extension"]).loc[pd.MultiIndex.from_product([ALL_ORDER, EXT_ORDER])].reset_index()
    return out


UNITS = {"GHG": "kg CO₂e", "Land": "km²", "Water": "Mm³", "Material": "kt"}
EXT_TITLES = {"GHG": "GHG", "Land": "Land use", "Water": "Water consumption", "Material": "Material use"}

def draw_downward_grouped_bars(ax, labels, vals_no, vals_rb, ylabel, show_legend=False,
                               show_both=True, q_no=None, q_rb=None, label_below=True,
                               pct_no=None, pct_rb=None):
    # All bar heights and confidence bounds are absolute footprint reductions.
    x = np.arange(len(labels), dtype=float)
    width = .34
    vn = np.asarray(vals_no, dtype=float)
    vr = np.asarray(vals_rb, dtype=float)
    ax.bar(x-width/2, -vn, width, color=BLUE, edgecolor=BOX_EDGE, linewidth=.6)
    ax.bar(x+width/2, -vr, width, color=RED, edgecolor=BOX_EDGE, linewidth=.6)
    if q_no is not None:
        low, high = [np.asarray(a) for a in q_no]
        ax.errorbar(x-width/2, -vn, yerr=[high-vn, vn-low], fmt='none',
                    ecolor=DARK_BLUE, capsize=3, elinewidth=1)
    if q_rb is not None:
        low, high = [np.asarray(a) for a in q_rb]
        ax.errorbar(x+width/2, -vr, yerr=[high-vr, vr-low], fmt='none',
                    ecolor=DARK_RED, capsize=3, elinewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=10, ha='right')
    ax.set_ylabel(ylabel)
    ax.axhline(0, color='black', lw=.8)
    ax.grid(axis='y', ls='--', alpha=.25)
    ax.set_axisbelow(True)
    ymax = max(np.max(vn), np.max(vr), 1e-12)
    for q in [q_no, q_rb]:
        if q is not None:
            ymax=max(ymax, np.max(q[1]))
    ax.set_ylim(-ymax*1.42, ymax*.1)
    ax.ticklabel_format(axis='y', style='sci', scilimits=(0,3))
    if pct_no is not None and pct_rb is not None:
        # Percentage labels are placed to the right of each bar near its tip,
        # not on the centerline where error bars may overlap.
        for centers, values, percs in [(x-width/2, vn, pct_no), (x+width/2, vr, pct_rb)]:
            for xi, v, pct in zip(centers, values, percs):
                ax.annotate(f'{pct:.2f}%', (xi, -v), xytext=(5, -4),
                            textcoords='offset points', fontsize=8, ha='left', va='top')
    if show_legend:
        return [Patch(facecolor=BLUE, edgecolor=BOX_EDGE, label='Excluding rebound'),
                Patch(facecolor=RED, edgecolor=BOX_EDGE, label='Including rebound')]
    return None


def fig_reference_individual(ref: pd.DataFrame):
    print_section("REFERENCE CASE POINT ESTIMATES — INDIVIDUAL INTERVENTIONS")
    sub = ref[ref["intervention"].isin(IND_ORDER)].copy()
    sub = sub.set_index(["intervention", "extension"]).loc[pd.MultiIndex.from_product([IND_ORDER, EXT_ORDER])].reset_index()
    print(sub.rename(columns={"pct_reduction_no_rebound": "reduction_pct_no_rebound",
                              "pct_reduction_rebound": "reduction_pct_rebound"}).to_string(index=False))
    sub.to_csv(TABDIR / "reference_case_individual.csv", index=False)

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.5))
    axes = axes.flatten()
    handles = None
    for ax, ext in zip(axes, EXT_ORDER):
        g = sub[sub["extension"] == ext].set_index("intervention").loc[IND_ORDER].reset_index()
        labels = [DISPLAY[i] for i in IND_ORDER]
        handles = draw_downward_grouped_bars(
            ax, labels,
            (g["baseline"]-g["after_no_rebound"]).values,
            (g["baseline"]-g["after_rebound"]).values,
            f"Reduction potential ({UNITS[ext]})",
            show_legend=True, pct_no=g["pct_reduction_no_rebound"].values,
            pct_rb=g["pct_reduction_rebound"].values,
        )
        ax.set_title(EXT_TITLES[ext])
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .025), ncol=2, frameon=True)
    fig.tight_layout(rect=[0, 0.11, 1, 1])
    fig.subplots_adjust(bottom=0.19)
    save_png(fig, "figure_01_reference_individual")


def fig_reference_combined(ref: pd.DataFrame):
    print_section("REFERENCE CASE POINT ESTIMATES — COMBINED INTERVENTION")
    sub = ref[ref["intervention"] == "combined"].copy().set_index("extension").loc[EXT_ORDER].reset_index()
    print(sub.rename(columns={"pct_reduction_no_rebound": "reduction_pct_no_rebound",
                              "pct_reduction_rebound": "reduction_pct_rebound"}).to_string(index=False))
    sub.to_csv(TABDIR / "reference_case_combined.csv", index=False)

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.3))
    axes = axes.flatten()
    handles = None
    for ax, ext in zip(axes, EXT_ORDER):
        g = sub[sub["extension"] == ext]
        labels = [DISPLAY["combined"]]
        handles = draw_downward_grouped_bars(
            ax, labels,
            (g["baseline"]-g["after_no_rebound"]).values,
            (g["baseline"]-g["after_rebound"]).values,
            f"Reduction potential ({UNITS[ext]})",
            show_legend=True, pct_no=g["pct_reduction_no_rebound"].values,
            pct_rb=g["pct_reduction_rebound"].values,
        )
        ax.set_title(EXT_TITLES[ext])
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .025), ncol=2, frameon=True)
    fig.tight_layout(rect=[0, 0.11, 1, 1])
    fig.subplots_adjust(bottom=0.19)
    save_png(fig, "figure_02_reference_combined")


def fig_mc_bars_individual(summary: pd.DataFrame):
    print_section("MONTE CARLO GHG DISTRIBUTIONS — INDIVIDUAL INTERVENTIONS")
    sub = summary[(summary["intervention"].isin(IND_ORDER)) & (summary["extension"] == "GHG")].copy()
    sub = sub.set_index("intervention").loc[IND_ORDER].reset_index()
    print(sub[["intervention", "extension", "N", "baseline", "mean_no", "mean_rb", "std_rb", "median_rb", "p2_5_rb", "p97_5_rb"]].to_string(index=False))
    sub.to_csv(TABDIR / "mc_ghg_summary_individual.csv", index=False)

    fig, ax = plt.subplots(figsize=(9.2, 6.2))
    handles = draw_downward_grouped_bars(
        ax,
        [DISPLAY[i] for i in IND_ORDER],
        (sub["baseline"]*sub["mean_no"]/100).values,
        (sub["baseline"]*sub["mean_rb"]/100).values,
        "Reduction potential (kg CO₂e)",
        show_legend=True,
        q_no=((sub["baseline"]*sub["p2_5_no"]/100).values,
              (sub["baseline"]*sub["p97_5_no"]/100).values),
        q_rb=((sub["baseline"]*sub["p2_5_rb"]/100).values,
              (sub["baseline"]*sub["p97_5_rb"]/100).values),
        pct_no=sub["mean_no"].values, pct_rb=sub["mean_rb"].values,
    )
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .025), ncol=2, frameon=True)
    fig.tight_layout(rect=[0, 0.12, 1, 1])
    fig.subplots_adjust(bottom=0.22)
    save_png(fig, "figure_03_mc_bars_individual")


def fig_mc_bars_combined(summary: pd.DataFrame):
    print_section("MONTE CARLO GHG DISTRIBUTIONS — COMBINED INTERVENTION")
    sub = summary[(summary["intervention"] == "combined") & (summary["extension"] == "GHG")].copy()
    print(sub[["intervention", "extension", "N", "baseline", "mean_no", "mean_rb", "std_rb", "median_rb", "p2_5_rb", "p97_5_rb"]].to_string(index=False))
    sub.to_csv(TABDIR / "mc_ghg_summary_combined.csv", index=False)

    fig, ax = plt.subplots(figsize=(6.7, 5.8))
    handles = draw_downward_grouped_bars(
        ax,
        [DISPLAY["combined"]],
        (sub["baseline"]*sub["mean_no"]/100).values,
        (sub["baseline"]*sub["mean_rb"]/100).values,
        "Reduction potential (kg CO₂e)",
        show_legend=True,
        q_no=((sub["baseline"]*sub["p2_5_no"]/100).values,
              (sub["baseline"]*sub["p97_5_no"]/100).values),
        q_rb=((sub["baseline"]*sub["p2_5_rb"]/100).values,
              (sub["baseline"]*sub["p97_5_rb"]/100).values),
        pct_no=sub["mean_no"].values, pct_rb=sub["mean_rb"].values,
    )
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .025), ncol=2, frameon=True)
    fig.tight_layout(rect=[0, 0.12, 1, 1])
    fig.subplots_adjust(bottom=0.22)
    save_png(fig, "figure_09_mc_bars_combined")


def ghg_subset(mc, intervention):
    g = mc[(mc["intervention"] == intervention) & (mc["extension"] == "GHG")].copy().sort_values("run_id")
    # Convert remaining-scale factors to physical reduction rates for analysis.
    g["transport_reduction"] = 1.0 - g["transport_Ry"]
    g["beef_reduction"] = 1.0 - g["beef_Rs"]
    return g


def fig_scatter_and_histograms(mc: pd.DataFrame):
    # Diet scatter
    diet = ghg_subset(mc, "diet")
    fig, ax = plt.subplots(figsize=(7, 5.8))
    sc = ax.scatter(diet["penetration"], diet["reduction_pct_rebound"], c=diet["rebound_share"],
                    cmap=CMAP_REBOUND, s=10, alpha=0.55, edgecolor="none")
    ax.set_xlabel("Dietary penetration")
    ax.set_ylabel("GHG footprint reduction (%)")
    ax.grid(True, linestyle="--", alpha=0.3)
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label("Rebound share")
    save_png(fig, "figure_04_diet_scatter")

    # Diet histogram
    fig, ax = plt.subplots(figsize=(7, 5.2))
    ax.hist(diet["reduction_pct_rebound"], bins=45, alpha=0.80, color=BLUE, edgecolor=BOX_EDGE, linewidth=.5)
    ax.set_xlabel("GHG footprint reduction (%)")
    ax.set_ylabel("Frequency")
    ax.grid(True, linestyle="--", alpha=0.25)
    save_png(fig, "figure_05_diet_histogram")

    # Transport scatter
    tr = ghg_subset(mc, "transport")
    fig, ax = plt.subplots(figsize=(7, 5.8))
    sc = ax.scatter(100*(1-tr["transport_Ry"]), tr["reduction_pct_rebound"], c=tr["rebound_share"],
                    cmap=CMAP_REBOUND, s=10, alpha=0.55, edgecolor="none")
    ax.set_xlabel("Air-travel expenditure reduction (%)")
    ax.set_ylabel("GHG footprint reduction (%)")
    ax.grid(True, linestyle="--", alpha=0.3)
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label("Rebound share")
    save_png(fig, "figure_06_transport_scatter")

    # Transport histogram
    fig, ax = plt.subplots(figsize=(7, 5.2))
    ax.hist(tr["reduction_pct_rebound"], bins=45, alpha=0.80, color=BLUE, edgecolor=BOX_EDGE, linewidth=.5)
    ax.set_xlabel("GHG footprint reduction (%)")
    ax.set_ylabel("Frequency")
    ax.grid(True, linestyle="--", alpha=0.25)
    save_png(fig, "figure_07_transport_histogram")

    # Beef scatter
    beef = ghg_subset(mc, "beef")
    fig, ax = plt.subplots(figsize=(7, 5.8))
    ax.scatter(100*(1-beef["beef_Rs"]), beef["reduction_pct_rebound"], color=SCATTER_BLUE, s=10, alpha=0.6, edgecolor="none")
    ax.set_xlabel("Beef GHG intensity reduction (%)")
    ax.set_ylabel("GHG footprint reduction (%)")
    ax.grid(True, linestyle="--", alpha=0.3)
    save_png(fig, "figure_08_beef_scatter")

    # Beef histogram (MC results including rebound; equivalent to no rebound for S-only intervention)
    fig, ax = plt.subplots(figsize=(7, 5.2))
    ax.hist(beef["reduction_pct_rebound"], bins=45, alpha=0.80,
            color=BLUE, edgecolor=BOX_EDGE, linewidth=.5)
    ax.set_xlabel("GHG footprint reduction (%)")
    ax.set_ylabel("Frequency")
    ax.grid(True, linestyle="--", alpha=0.25)
    save_png(fig, "figure_08b_beef_histogram")

    # Combined histogram
    comb = ghg_subset(mc, "combined")
    fig, ax = plt.subplots(figsize=(7, 5.2))
    ax.hist(comb["reduction_pct_rebound"], bins=45, alpha=0.80, color=BLUE, edgecolor=BOX_EDGE, linewidth=.5)
    ax.set_xlabel("GHG footprint reduction (%)")
    ax.set_ylabel("Frequency")
    ax.grid(True, linestyle="--", alpha=0.25)
    save_png(fig, "figure_11_combined_histogram")


def standardized_regression(df: pd.DataFrame, y_col: str, x_cols: list[str]):
    temp = df[x_cols + [y_col]].dropna().copy()
    X = temp[x_cols].astype(float)
    y = temp[y_col].astype(float)

    Xz = (X - X.mean()) / X.std(ddof=0)
    yz = (y - y.mean()) / y.std(ddof=0)
    Xz = sm.add_constant(Xz)
    model = sm.OLS(yz, Xz).fit()
    coefs = {k: float(v) for k, v in model.params.items() if k != "const"}
    return coefs, float(model.rsquared)


def approximate_shapley_r2(df: pd.DataFrame, y_col: str, x_cols: list[str]):
    # Average incremental R2 over all predictor orderings
    temp = df[x_cols + [y_col]].dropna().copy()
    X = temp[x_cols].astype(float)
    y = temp[y_col].astype(float)

    def r2(cols):
        if len(cols) == 0:
            return 0.0
        Xi = sm.add_constant(X[list(cols)])
        return float(sm.OLS(y, Xi).fit().rsquared)

    contrib = {c: 0.0 for c in x_cols}
    perms = list(itertools.permutations(x_cols))
    for perm in perms:
        prev = []
        prev_r2 = 0.0
        for c in perm:
            new_cols = prev + [c]
            new_r2 = r2(new_cols)
            contrib[c] += new_r2 - prev_r2
            prev, prev_r2 = new_cols, new_r2
    for c in contrib:
        contrib[c] /= len(perms)
    total = sum(contrib.values())
    share = {c: (100 * v / total if total > 0 else np.nan) for c, v in contrib.items()}
    return share


def effect_5_to_95(df: pd.DataFrame, x_col: str, y_col: str,
                   all_predictors: list[str]):
    # Adjusted 5th-to-95th effect from the same additive regression;
    # avoids the confounding from comparing two unrelated random draws.
    sub = df[all_predictors + [y_col]].dropna()
    fit = sm.OLS(sub[y_col], sm.add_constant(sub[all_predictors])).fit()
    delta = sub[x_col].quantile(.95) - sub[x_col].quantile(.05)
    return float(fit.params[x_col] * delta)


def sensitivity_analysis(mc: pd.DataFrame):
    rows = []
    inter_rows = []
    for intervention in ALL_ORDER:
        g = ghg_subset(mc, intervention)
        x_cols = PARAMETERS[intervention]
        y_col = "reduction_pct_rebound"
        coefs, r2 = standardized_regression(g, y_col, x_cols)
        shapley = approximate_shapley_r2(g, y_col, x_cols)
        for x in x_cols:
            sub = g[[x, y_col]].dropna()
            rows.append({
                "intervention": intervention,
                "parameter": DISPLAY[x],
                "pearson_r": pearsonr(sub[x], sub[y_col]).statistic,
                "spearman_rho": spearmanr(sub[x], sub[y_col]).statistic,
                "SRC": coefs.get(x, np.nan),
                "shapley_R2_share_pct": shapley.get(x, np.nan),
                "effect_5th_to_95th_pp": effect_5_to_95(g, x, y_col, x_cols),
                "additive_model_R2": r2,
            })
        if len(x_cols) >= 2:
            temp = g[x_cols + [y_col]].dropna().copy()
            for a, b in itertools.combinations(x_cols, 2):
                temp[f"{a}:{b}"] = temp[a] * temp[b]
            zcols = x_cols + [c for c in temp.columns if ":" in c]
            X = temp[zcols]
            Xz = (X - X.mean()) / X.std(ddof=0)
            yz = (temp[y_col] - temp[y_col].mean()) / temp[y_col].std(ddof=0)
            fit = sm.OLS(yz, sm.add_constant(Xz)).fit()
            for c in [c for c in zcols if ":" in c]:
                inter_rows.append({
                    "intervention": intervention,
                    "term": c,
                    "SRC": fit.params.get(c, np.nan),
                })
    sens = pd.DataFrame(rows)
    inter = pd.DataFrame(inter_rows)
    sens.to_csv(TABDIR / "sensitivity_parameters_all.csv", index=False)
    inter.to_csv(TABDIR / "sensitivity_interactions_all.csv", index=False)

    print_section("SENSITIVITY DIAGNOSTICS: PEARSON, SPEARMAN, SRC, SHAPLEY R2, PRACTICAL EFFECTS")
    print("\nsensitivity_parameters_all")
    print(sens.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    if len(inter):
        print("\nsensitivity_interactions_all")
        print(inter.to_string(index=False, float_format=lambda x: f"{x:.5f}"))

    for intervention in ALL_ORDER:
        part = sens[sens["intervention"] == intervention]
        part.to_csv(TABDIR / f"sensitivity_{intervention}.csv", index=False)
        print(f"\nsensitivity_{intervention}")
        print(part.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    return sens, inter


def fig_correlogram_combined(mc: pd.DataFrame):
    comb = ghg_subset(mc, "combined")[["penetration", "rebound_share", "transport_reduction", "beef_reduction", "reduction_pct_rebound"]].copy()
    corr = comb.corr(numeric_only=True)
    corr.index = ["Reduction inc. rebound" if i == "reduction_pct_rebound" else DISPLAY.get(i, i) for i in corr.index]
    corr.columns = ["Reduction inc. rebound" if i == "reduction_pct_rebound" else DISPLAY.get(i, i) for i in corr.columns]
    corr.to_csv(TABDIR / "combined_input_outcome_correlations.csv")

    print_section("COMBINED INPUT–OUTCOME CORRELATIONS")
    print(corr.round(5).to_string())

    fig, ax = plt.subplots(figsize=(8.2, 6.8))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(np.arange(len(corr.columns)))
    ax.set_yticks(np.arange(len(corr.index)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right")
    ax.set_yticklabels(corr.index)
    for i in range(corr.shape[0]):
        for j in range(corr.shape[1]):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=9)
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Correlation")
    save_png(fig, "figure_10_combined_correlogram")


def nested_prefix_convergence(mc: pd.DataFrame, sens: pd.DataFrame):
    print_section("NESTED-PREFIX CONVERGENCE (ALL FOUR SCENARIOS; GHG; AFTER REBOUND)")
    dist_rows = []
    src_rows = []
    maxdev_rows = []
    boot_rows = []

    ref_stats = {}
    ref_src = {}
    for intervention in ALL_ORDER:
        g_all = ghg_subset(mc, intervention).sort_values("run_id").reset_index(drop=True)
        ref = g_all.iloc[:50000]
        ref_stats[intervention] = {
            "mean": ref["reduction_pct_rebound"].mean(),
            "p2_5": ref["reduction_pct_rebound"].quantile(0.025),
            "median": ref["reduction_pct_rebound"].median(),
            "p97_5": ref["reduction_pct_rebound"].quantile(0.975),
        }
        ref_src[intervention], _ = standardized_regression(ref, "reduction_pct_rebound", PARAMETERS[intervention])

        for n in CHECKPOINTS:
            sub = g_all.iloc[:n]
            vals = sub["reduction_pct_rebound"]
            dist_rows.append({
                "intervention": intervention,
                "iterations": n,
                "mean": vals.mean(),
                "std": vals.std(ddof=1),
                "p2_5": vals.quantile(0.025),
                "p25": vals.quantile(0.25),
                "median": vals.median(),
                "p75": vals.quantile(0.75),
                "p97_5": vals.quantile(0.975),
            })
            src, _ = standardized_regression(sub, "reduction_pct_rebound", PARAMETERS[intervention])
            src_rows.append({
                "intervention": intervention,
                "iterations": n,
                "penetration": src.get("penetration", np.nan),
                "rebound_share": src.get("rebound_share", np.nan),
                "transport_reduction": src.get("transport_reduction", np.nan),
                "beef_reduction": src.get("beef_reduction", np.nan),
            })

            # bootstrap SEs for selected percentiles
            if n >= 1000:
                rng = np.random.default_rng(1234 + n)
                reps = 300
                boots = []
                arr = vals.to_numpy()
                for _ in range(reps):
                    sample = rng.choice(arr, size=n, replace=True)
                    boots.append([
                        np.quantile(sample, 0.025),
                        np.quantile(sample, 0.50),
                        np.quantile(sample, 0.975),
                    ])
                boots = np.asarray(boots)
                boot_rows.append({
                    "intervention": intervention,
                    "iterations": n,
                    "p2_5": np.quantile(arr, 0.025),
                    "median": np.quantile(arr, 0.50),
                    "p97_5": np.quantile(arr, 0.975),
                    "bootstrap_SE_p2_5_pp": boots[:, 0].std(ddof=1),
                    "bootstrap_SE_median_pp": boots[:, 1].std(ddof=1),
                    "bootstrap_SE_p97_5_pp": boots[:, 2].std(ddof=1),
                    "bootstrap_reps": reps,
                })

    dist = pd.DataFrame(dist_rows)
    src_df = pd.DataFrame(src_rows)
    boot = pd.DataFrame(boot_rows)

    for intervention in ALL_ORDER:
        d = dist[dist["intervention"] == intervention].set_index("iterations")
        s = src_df[src_df["intervention"] == intervention].set_index("iterations")
        for n in CHECKPOINTS:
            row = d.loc[n]
            pct_dev = max(
                abs(row["p2_5"] - ref_stats[intervention]["p2_5"]),
                abs(row["median"] - ref_stats[intervention]["median"]),
                abs(row["p97_5"] - ref_stats[intervention]["p97_5"]),
            )
            src_dev = 0.0
            for p in PARAMETERS[intervention]:
                key = p
                src_dev = max(src_dev, abs(s.loc[n, key] - ref_src[intervention].get(p, np.nan)))
            maxdev_rows.append({
                "intervention": intervention,
                "iterations": n,
                "max_abs_percentile_deviation_pp": pct_dev,
                "max_abs_SRC_deviation": src_dev,
            })
    maxdev = pd.DataFrame(maxdev_rows)

    dist.to_csv(TABDIR / "convergence_distribution_stats.csv", index=False)
    src_df.to_csv(TABDIR / "convergence_src_coefficients.csv", index=False)
    maxdev.to_csv(TABDIR / "convergence_max_absolute_deviations.csv", index=False)
    boot.to_csv(TABDIR / "convergence_bootstrap_percentile_SE.csv", index=False)

    print("\nconvergence_distribution_stats")
    print(dist.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    print("\nconvergence_src_coefficients")
    print(src_df.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    print("\nconvergence_max_absolute_deviations")
    print(maxdev.to_string(index=False, float_format=lambda x: f"{x:.5f}"))

    print_section("BOOTSTRAP STANDARD ERRORS OF 2.5TH, MEDIAN, 97.5TH PERCENTILES")
    print("\nconvergence_bootstrap_percentile_SE")
    print(boot.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    return dist, src_df, maxdev, boot


def fig_boxplots_individual(mc: pd.DataFrame):
    """Nested-prefix transparent boxplots, both grouped and four-panel layouts.

    Each box uses the first N draws of its intervention, not independent reruns.
    The dots are a reproducible, lightly jittered subset of the actual samples.
    """
    rng = np.random.default_rng(42)
    palette = ["#c2d8e6", "#99b7cf", "#7e9bad", "#9eabc1", "#50758f"]
    data = {}
    rows = []
    for scenario in ALL_ORDER:
        values = ghg_subset(mc, scenario).sort_values("run_id")["reduction_pct_rebound"].to_numpy()
        if len(values) < max(CHECKPOINTS):
            raise ValueError(f"{scenario} contains only {len(values)} runs; need {max(CHECKPOINTS)}")
        data[scenario] = []
        for n in CHECKPOINTS:
            subset = values[:n]
            data[scenario].append(subset)
            rows.append(dict(intervention=scenario, iterations=n, mean=np.mean(subset),
                             std=np.std(subset, ddof=1), p2_5=np.percentile(subset, 2.5),
                             p25=np.percentile(subset, 25), median=np.median(subset),
                             p75=np.percentile(subset, 75), p97_5=np.percentile(subset, 97.5)))

    stats = pd.DataFrame(rows)
    stats.to_csv(TABDIR / "figure_14_nested_boxplot_summary.csv", index=False)
    print_section("FIGURE 14 — NESTED MC GHG FOOTPRINT REDUCTION DISTRIBUTIONS")
    print("Each box uses the first N Monte Carlo draws; dots show a small sample of those draws.")
    print(stats.to_string(index=False, float_format=lambda x: f"{x:.5f}"))

    def draw_box(ax, subset, position, color, width, dot_count=80, jitter=0.11):
        bp = ax.boxplot([subset], positions=[position], widths=[width],
                        showfliers=False, patch_artist=True, manage_ticks=False,
                        medianprops=dict(color=DARK_BLUE, linewidth=1.3),
                        whiskerprops=dict(color=DARK_BLUE, linewidth=1.0),
                        capprops=dict(color=DARK_BLUE, linewidth=1.0))
        patch = bp["boxes"][0]
        patch.set_facecolor(color)
        patch.set_alpha(.23)
        patch.set_edgecolor(DARK_BLUE)
        patch.set_linewidth(1.0)
        points = rng.choice(subset, size=min(dot_count, len(subset)), replace=False)
        ax.scatter(position + rng.uniform(-jitter, jitter, size=len(points)), points,
                   color=color, alpha=.30, s=5.5, linewidths=0, zorder=1)

    # Figure 14a: four intervention groups, five boxes within each group.
    fig, ax = plt.subplots(figsize=(15, 7))
    offsets = np.linspace(-.33, .33, len(CHECKPOINTS))
    for i, intervention in enumerate(ALL_ORDER):
        for j, subset in enumerate(data[intervention]):
            draw_box(ax, subset, i + 1 + offsets[j], palette[j], width=.13,
                     dot_count=55, jitter=.045)
    ax.set_xticks(np.arange(1, 5))
    ax.set_xticklabels([DISPLAY[i] for i in ALL_ORDER])
    ax.set_ylabel("GHG footprint reduction (%)")
    ax.yaxis.grid(True, linestyle="--", alpha=.25)
    ax.set_axisbelow(True)
    handles = [Patch(facecolor=c, alpha=.5, edgecolor=DARK_BLUE, label=f"N = {n:,}")
               for c, n in zip(palette, CHECKPOINTS)]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .025), ncol=5, frameon=True)
    fig.tight_layout(rect=[0, .10, 1, 1])
    save_png(fig, "figure_14a_boxplots_all_interventions")

    # Figure 14b: one subplot per intervention, with five boxes in each.
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=False)
    for ax, intervention in zip(axes.flat, ALL_ORDER):
        for j, subset in enumerate(data[intervention]):
            draw_box(ax, subset, j + 1, palette[j], width=.58,
                     dot_count=110, jitter=.17)
        ax.set_title(DISPLAY[intervention])
        ax.set_xticks(range(1, 6))
        ax.set_xticklabels([f"{n:,}" for n in CHECKPOINTS], rotation=20)
        ax.set_xlabel("Monte Carlo iterations")
        ax.set_ylabel("GHG footprint reduction (%)")
        ax.yaxis.grid(True, linestyle="--", alpha=.25)
        ax.set_axisbelow(True)
    fig.tight_layout()
    save_png(fig, "figure_14b_boxplots_four_panels")

def fig_runtime(res: pd.DataFrame):
    chk = res[res["checkpoint"] == "checkpoint"].copy()
    print_section("RUNTIME / CPU / MEMORY (MEASURED CHECKPOINTS, NOT RE-RUN BENCHMARKS)")
    runtime_rows = []
    for intervention in ALL_ORDER:
        g = chk[(chk["intervention"] == intervention) & (chk["completed_runs"].isin(CHECKPOINTS))].copy()
        for _, r in g.iterrows():
            runtime_rows.append({
                "intervention": intervention,
                "iterations": int(r["completed_runs"]),
                "runtime_seconds": r["scenario_wall_seconds"],
                "seconds_per_iteration": r["scenario_wall_seconds"] / r["completed_runs"],
                "avg_worker_core_equivalents": r["scenario_total_cpu_seconds"] / r["scenario_wall_seconds"] if r["scenario_wall_seconds"] else np.nan,
                "sampled_private_memory_mb": r["sampled_parent_plus_workers_uss_mb"],
            })
    runtime_df = pd.DataFrame(runtime_rows)
    runtime_df.to_csv(TABDIR / "runtime_iteration_summary.csv", index=False)
    print("\nruntime_iteration_summary")
    print(runtime_df.to_string(index=False, float_format=lambda x: f"{x:.5f}"))

    # Figure 12: runtime
    fig, ax = plt.subplots(figsize=(8.8, 6))
    for intervention, color in zip(ALL_ORDER, ["#91afc7", "#6f8fa7", "#4f6c84", "#b37c7a"]):
        g = runtime_df[runtime_df["intervention"] == intervention]
        ax.plot(g["iterations"], g["runtime_seconds"], marker="o", linewidth=1.7, markersize=4,
                label=DISPLAY[intervention], color=color)
    ax.set_xlabel("Iterations")
    ax.set_ylabel("Runtime (seconds)")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(loc="upper left", frameon=True)
    save_png(fig, "figure_12_runtime_checkpoints")

    # Figure 13: computational requirements per iteration
    fig, axes = plt.subplots(2, 1, figsize=(8.8, 8.4), sharex=True)
    for intervention, color in zip(ALL_ORDER, ["#91afc7", "#6f8fa7", "#4f6c84", "#b37c7a"]):
        g = runtime_df[runtime_df["intervention"] == intervention]
        axes[0].plot(g["iterations"], g["seconds_per_iteration"], marker="o", linewidth=1.6, markersize=4,
                     label=DISPLAY[intervention], color=color)
        axes[1].plot(g["iterations"], g["sampled_private_memory_mb"], marker="o", linewidth=1.6, markersize=4,
                     label=DISPLAY[intervention], color=color)
    axes[0].set_ylabel("Avg. runtime/iteration (s)")
    axes[1].set_ylabel("Sampled private memory (MB)")
    axes[1].set_xlabel("Number of Monte Carlo iterations completed")
    for ax in axes:
        ax.grid(True, linestyle="--", alpha=0.3)
    axes[0].legend(loc="upper right", frameon=True)
    save_png(fig, "figure_13_computational_requirements")


def fig_convergence(dist: pd.DataFrame, src_df: pd.DataFrame, maxdev: pd.DataFrame):
    # Figure 15a: percentile estimate convergence (absolute values)
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.8), sharex=True)
    axes = axes.flatten()
    for ax, intervention in zip(axes, ALL_ORDER):
        g = dist[dist["intervention"] == intervention].set_index("iterations").loc[CHECKPOINTS].reset_index()
        ax.plot(g["iterations"], g["p2_5"], marker="o", color=PERCENTILE_COLORS["p2.5"], label="2.5th percentile")
        ax.plot(g["iterations"], g["median"], marker="o", color=PERCENTILE_COLORS["median"], label="Median")
        ax.plot(g["iterations"], g["p97_5"], marker="o", color=PERCENTILE_COLORS["p97.5"], label="97.5th percentile")
        ax.set_title(DISPLAY[intervention])
        ax.set_ylabel("GHG footprint reduction (%)")
        ax.grid(True, linestyle="--", alpha=0.3)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.015),
               ncol=3, frameon=True)
    for ax in axes[-2:]:
        ax.set_xlabel("Iterations")
    fig.tight_layout(rect=[0, 0.12, 1, 1])
    save_png(fig, "figure_15a_convergence_percentiles")

    # Figure 15b: sensitivity convergence
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.8), sharex=True)
    axes = axes.flatten()
    param_colors = {"penetration": "#7e98ad", "rebound_share": "#a66d6d", "transport_reduction": "#6d8ca6", "beef_reduction": "#7f7f7f"}
    for ax, intervention in zip(axes, ALL_ORDER):
        g = src_df[src_df["intervention"] == intervention].set_index("iterations").loc[CHECKPOINTS].reset_index()
        for col in ["penetration", "rebound_share", "transport_reduction", "beef_reduction"]:
            if col in g and g[col].notna().any():
                ax.plot(g["iterations"], g[col], marker="o", linewidth=1.5, color=param_colors[col],
                        label=DISPLAY.get(col, col))
        ax.set_title(DISPLAY[intervention])
        ax.set_ylabel("SRC")
        ax.grid(True, linestyle="--", alpha=0.3)
    handles, labels = [], []
    for ax in axes:
        h, l = ax.get_legend_handles_labels()
        for hh, ll in zip(h, l):
            if ll not in labels:
                handles.append(hh)
                labels.append(ll)
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.015),
               ncol=min(4, len(labels)), frameon=True)
    for ax in axes[-2:]:
        ax.set_xlabel("Iterations")
    fig.tight_layout(rect=[0, 0.12, 1, 1])
    save_png(fig, "figure_15b_convergence_src")

    # Figure 15c: max deviations
    fig, ax = plt.subplots(figsize=(9.2, 6.2))
    x = np.arange(len(ALL_ORDER))
    width = 0.14
    for j, n in enumerate(CHECKPOINTS):
        g = maxdev[maxdev["iterations"] == n].set_index("intervention").loc[ALL_ORDER].reset_index()
        ax.bar(x + (j - (len(CHECKPOINTS)-1)/2)*width,
               g["max_abs_percentile_deviation_pp"], width,
               color=CONV_COLORS[j], edgecolor=BOX_EDGE, linewidth=0.5,
               label=f"N = {n:,}")
    ax.set_xticks(x)
    ax.set_xticklabels([DISPLAY[i] for i in ALL_ORDER], rotation=10, ha="right")
    ax.set_ylabel("Max absolute percentile deviation (percentage points)")
    ax.grid(True, linestyle="--", alpha=0.25)
    ax.legend(loc="upper right", frameon=True)
    save_png(fig, "figure_15c_convergence_deviations")


def additional_outputs(summary: pd.DataFrame):
    print_section("REFERENCE CASE POINT ESTIMATES — INDIVIDUAL AND COMBINED")
    # This heading is printed via fig_reference_* already; this function prints summary table from MC for all extensions.
    print("\nmc_all_extensions_summary")
    print(summary[["intervention", "extension", "N", "baseline", "mean_no", "mean_rb", "std_rb", "median_rb", "p2_5_rb", "p97_5_rb"]].to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    summary.to_csv(TABDIR / "mc_all_extensions_summary.csv", index=False)




def additional_diagnostics(mc: pd.DataFrame, dist: pd.DataFrame):
    """Descriptive extra figures, no additional model inference."""
    print_section("ADDITIONAL DIAGNOSTICS — REBOUND PENALTY AND MEAN CONVERGENCE")
    ghg = mc.loc[mc["extension"] == "GHG", [
        "intervention", "run_id", "reduction_pct_no_rebound", "reduction_pct_rebound"]].copy()
    ghg["rebound_penalty_pp"] = (ghg["reduction_pct_no_rebound"]
                                  - ghg["reduction_pct_rebound"])
    penalty = (ghg.groupby("intervention", sort=False)["rebound_penalty_pp"]
               .agg(N="size", mean_pp="mean", median_pp="median", std_pp="std",
                    min_pp="min", max_pp="max").reindex(ALL_ORDER).reset_index())
    penalty.to_csv(TABDIR / "additional_rebound_penalty_GHG.csv", index=False)
    print("\nadditional_rebound_penalty_GHG")
    print(penalty.to_string(index=False, float_format=lambda x: f"{x:.5f}"))

    fig, ax = plt.subplots(figsize=(8.6, 5.5))
    x = np.arange(len(ALL_ORDER))
    ax.bar(x, penalty["mean_pp"], color=RED, edgecolor=BOX_EDGE, linewidth=0.6)
    ax.set_xticks(x, [DISPLAY[i] for i in ALL_ORDER], rotation=10, ha="right")
    ax.set_ylabel("Mean rebound penalty (percentage points)")
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    ax.set_axisbelow(True)
    save_png(fig, "figure_16_mean_rebound_penalty")

    rows=[]
    for intervention in ALL_ORDER:
        g = dist.loc[dist["intervention"] == intervention].set_index("iterations")
        reference = float(g.loc[max(CHECKPOINTS), "mean"])
        for n in CHECKPOINTS:
            rows.append({"intervention": intervention, "iterations": n,
                         "mean_GHG_reduction_pct": float(g.loc[n, "mean"]),
                         "absolute_difference_from_N50000_pp":
                         abs(float(g.loc[n, "mean"]) - reference)})
    mean_conv = pd.DataFrame(rows)
    mean_conv.to_csv(TABDIR / "additional_mean_convergence.csv", index=False)
    print("\nadditional_mean_convergence")
    print(mean_conv.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    fig, ax = plt.subplots(figsize=(9, 5.5))
    colors = ["#91afc7", "#6f8fa7", "#4f6c84", "#b37c7a"]
    for name, c in zip(ALL_ORDER, colors):
        g = mean_conv.loc[mean_conv["intervention"] == name]
        ax.plot(g["iterations"], g["absolute_difference_from_N50000_pp"],
                marker="o", color=c, label=DISPLAY[name], linewidth=1.6)
    ax.set_xlabel("MC iterations")
    ax.set_ylabel("Absolute deviation in mean GHG footprint reduction (percentage points)")
    ax.grid(True, linestyle="--", alpha=0.25)
    ax.legend(frameon=True)
    save_png(fig, "figure_17_mean_convergence_absolute_deviation")

def main():
    ref, mc, res = load_inputs()
    validate_inputs(ref, mc, res)
    summary = get_mc_summary(mc)
    additional_outputs(summary)
    fig_reference_individual(ref)
    fig_reference_combined(ref)
    fig_mc_bars_individual(summary)
    fig_scatter_and_histograms(mc)
    fig_mc_bars_combined(summary)
    sens, inter = sensitivity_analysis(mc)
    fig_correlogram_combined(mc)
    dist, src_df, maxdev, boot = nested_prefix_convergence(mc, sens)
    fig_runtime(res)
    fig_boxplots_individual(mc)
    fig_convergence(dist, src_df, maxdev)
    additional_diagnostics(mc, dist)
    print_section("ANALYSIS COMPLETE")
    print(f"Figures saved to: {FIGDIR}")
    print(f"Tables saved to:  {TABDIR}")


if __name__ == "__main__":
    main()

# %%
