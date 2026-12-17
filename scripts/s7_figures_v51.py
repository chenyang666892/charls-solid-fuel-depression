# -*- coding: utf-8 -*-
"""P1: v5.1 figures (300 dpi PNG + vector PDF), built at final print size."""
import os, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from statsmodels.genmod.cov_struct import Exchangeable

BASE = os.environ.get("CHARLS_BASE", ".")
OUT = f"{BASE}/manuscript/figures_v5_1"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "Arial", "font.size": 9, "axes.linewidth": 0.8})
NAVY, GREEN, BROWN, GREY = "#2F4B7C", "#2F6B3A", "#7A4B2F", "#555555"
R1 = json.load(open(f"{BASE}/s1_results.json"))
RC = json.load(open(f"{BASE}/s4_cumulative_results.json"))
SUP = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")
def sci(x, nd=1):
    m = f"{x:.{nd}e}"; mant, ex = m.split("e")
    return f"{mant}×10{str(int(ex)).translate(SUP)}"

def sci_tex(x, nd=1):
    m = f"{x:.{nd}e}"; mant, ex = m.split("e")
    return f"${mant}\\times10^{{{int(ex)}}}$"

def save(fig, stem):
    fig.savefig(f"{OUT}/{stem}.png", dpi=300)
    fig.savefig(f"{OUT}/{stem}.pdf")
    plt.close(fig)
    print("saved", stem, fig.get_size_inches())

# ================= Fig 1: flow + solid fuel share =================
fig = plt.figure(figsize=(7.09, 5.2))
gs = fig.add_gridspec(2, 1, height_ratios=[3.45, 1.15], left=0.012, right=0.988, top=0.955, bottom=0.06, hspace=0.20)
ax = fig.add_subplot(gs[0, 0]); ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")

def box(x, y, w, h, txt, fs=8.0, fc="#EEF3F8", ec="#4A6FA5", ls="-", tc="#111111"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.9",
                                linewidth=0.9, edgecolor=ec, facecolor=fc, linestyle=ls, zorder=2))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, color=tc, zorder=3, linespacing=1.12)

def arrow(x1, y1, x2, y2, ls="-", col=GREY, lw=0.8):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=7,
                                 lw=lw, color=col, linestyle=ls, zorder=1, shrinkA=0, shrinkB=0))

mx, mw = 1.0, 54.0
box(mx, 92, mw, 8.0, "2011 CHARLS respondents\n17,596 persons", fs=8.0)
box(mx, 76, mw, 12.0, "2011 fixed cohort\n17,198 persons\n83,746 person-wave records", fs=8.0)
box(mx, 62, mw, 9.0, "17,163 persons\n83,605 person-wave records", fs=8.0)
box(mx, 47, mw, 9.0, "16,557 persons\n70,472 person-wave records", fs=8.0)
box(mx, 29, mw, 12.0, "Main analytic sample\n16,515 persons\n69,592 person-wave records", fs=8.0, fc="#E8F1E6", ec=GREEN)
for y in [92, 76, 62, 47]:
    arrow(mx + mw/2, y, mx + mw/2, y - 2.5, lw=0.8)

ex, ew = 60.0, 39.0
exclusions = [
    (88.5, "Excluded: age unknown 36;\nage <45 362"),
    (73.0, "Excluded: missing baseline\ncovariates 141 records"),
    (56.5, "Excluded: CES-D-10 missing\n13,133 records (15.7%)"),
    (41.0, "Excluded: cooking-fuel data missing\n880 records"),
]
for yc, txt in exclusions:
    box(ex, yc - 3.3, ew, 6.6, txt, fs=7.8, fc="#F7F7F7", ec="#777777", ls=(0, (3, 2)), tc="#333333")
    ax.plot([mx + mw/2 + 0.9, ex - 0.8], [yc, yc], color="#999999", lw=0.7, ls=(0, (2, 2)), zorder=1)

box(0.5, 3.0, 46.0, 18.0,
    "Prior-wave exposure sample\n≥1 preceding observed wave\n15,088 persons / 54,687 records\n(adjusted for number of prior waves)",
    fs=7.8, fc="#F6F1E6", ec="#8A6D3B")
box(51.5, 3.0, 47.5, 18.0,
    "First-detection sub-cohort\nBaseline CES-D-10 <10 and cooking-fuel data available: 9,262\n8,480 with ≥1 follow-up CES-D-10\n24,104 records; 4,108 first detections",
    fs=7.8, fc="#EEF3F8", ec="#4A6FA5")
arrow(18.0, 29.0, 22.0, 21.0, lw=0.8)
arrow(38.0, 29.0, 70.0, 21.0, lw=0.8)
ax.set_title("A. Study population", loc="left", fontsize=9.5, fontweight="bold", pad=4)

ax2 = fig.add_subplot(gs[1, 0])
_pos = ax2.get_position(); ax2.set_position([0.085, _pos.y0, 0.90, _pos.height])
waves = ["2011", "2013", "2015", "2018", "2020", "2021–2023"]
share = [54.2, 46.9, 43.5, 33.1, 28.9, 26.1]
ax2.plot(waves, share, marker="o", color=GREEN, lw=1.4, ms=4.5, zorder=3)
offs = [(0, 1.8), (0, 1.8), (0, 1.8), (0, -4.0), (0, -4.0), (0, -4.0)]
for i, (v, off) in enumerate(zip(share, offs)):
    ax2.annotate(f"{v:.1f}", (i, v), xytext=off, textcoords="offset points", ha="center",
                 va="bottom" if off[1] > 0 else "top", fontsize=8, color="#222222",
                 bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))
ax2.set_ylim(0, 62); ax2.set_yticks([0, 20, 40, 60])
ax2.set_ylabel("Solid cooking fuel use (%)", fontsize=8.5)
ax2.set_title("B. Solid cooking fuel use by wave", loc="left", fontsize=9.5, fontweight="bold", pad=4)
ax2.tick_params(axis="x", labelsize=8)
ax2.tick_params(axis="y", labelsize=8)
for s in ["top", "right"]: ax2.spines[s].set_visible(False)
fig.savefig(f"{OUT}/fig1_flow_fuel.png", dpi=300)
fig.savefig(f"{OUT}/fig1_flow_fuel.pdf")
plt.close(fig); print("saved fig1")

# ================= Fig 2: categorical prior-wave exposure =================
fig, ax = plt.subplots(figsize=(7.09, 3.8))
fig.subplots_adjust(left=0.10, right=0.985, top=0.93, bottom=0.25)
xs = [0, 1, 2, 3]; labels = ["0\nn=20,676\n(reference)", "1\nn=14,541", "2\nn=9,015", "≥3\nn=10,455"]
est = [0.0] + [RC["cat"][c]["est"] for c in ["c1", "c2", "c3"]]
se = [0.0] + [RC["cat"][c]["se"] for c in ["c1", "c2", "c3"]]
for i, x in enumerate(xs):
    if i == 0:
        ax.plot(x, 0, "o", color=GREY, ms=5, mfc="white", mew=1.1, zorder=3)
    else:
        ax.errorbar(x, est[i], yerr=1.96 * se[i], fmt="o", color=NAVY, capsize=3, ms=5, lw=1.1, zorder=3)
        ax.annotate(f"{est[i]:.3f} ({est[i]-1.96*se[i]:.3f}–{est[i]+1.96*se[i]:.3f})",
                    (x, est[i]), xytext=(7, 0), textcoords="offset points", va="center", fontsize=8)
ax.axhline(0, color=GREY, lw=0.7, ls=":")
ax.set_xticks(xs); ax.set_xticklabels(labels, fontsize=8)
ax.set_xlim(-0.15, 4.55); ax.set_ylim(-0.05, 1.16)
ax.set_xlabel("Number of preceding waves with solid cooking fuel use", fontsize=9)
ax.set_ylabel("Difference in CES-D-10 score (95% CI)", fontsize=9)
ax.tick_params(axis="y", labelsize=8)
ax.text(0.015, 0.97, f"p for trend = {sci_tex(RC['trend']['p'])}\nper-wave β = {RC['trend']['est']:.3f} (95% CI {RC['trend']['ci_low']:.3f}–{RC['trend']['ci_high']:.3f})",
        ha="left", va="top", transform=ax.transAxes, fontsize=8, linespacing=1.2)
for s in ["top", "right"]: ax.spines[s].set_visible(False)
fig.savefig(f"{OUT}/fig2_cumulative_dose.png", dpi=300)
fig.savefig(f"{OUT}/fig2_cumulative_dose.pdf")
plt.close(fig); print("saved fig2")

# ================= Fig 3: subgroup forest =================
fig = plt.figure(figsize=(7.09, 5.8))
axA = fig.add_axes([0.145, 0.47, 0.34, 0.44])
rows = [("Male", "sex", 0.0), ("Female", "sex", 1.0),
        ("Age <60 (2011)", "age60", 0.0), ("Age ≥60 (2011)", "age60", 1.0),
        ("Rural", "urban", 0.0), ("Urban", "urban", 1.0),
        ("South", "north", 0.0), ("North", "north", 1.0)]
ys = [7.7, 6.9, 5.7, 4.9, 3.7, 2.9, 1.7, 0.9]
for y, (lab, var, lv) in zip(ys, rows):
    key = f"strat_{var}_{lv}" if f"strat_{var}_{lv}" in R1 else f"strat_{var}_{int(lv)}"
    r = R1[key]; b, se = r["est"], r["se"]
    axA.errorbar(b, y, xerr=1.96 * se, fmt="o", color=NAVY, capsize=2.8, ms=4.2, lw=1.05, zorder=3)
    axA.text(1.065, y, f"{b:.3f} ({b-1.96*se:.3f}–{b+1.96*se:.3f})", transform=axA.get_yaxis_transform(),
             fontsize=7.8, va="center", clip_on=False)
    axA.text(1.56, y, f"{r['n']:,} / {r['N']:,}", transform=axA.get_yaxis_transform(), fontsize=7.8, va="center", clip_on=False)
pair_info = [("sex", 7.3), ("age60", 5.3), ("urban", 3.3), ("north", 1.3)]
for var, mid in pair_info:
    p = R1[f"interaction_{var}"]["interaction_p"]
    q = R1["interaction_FDR"][var]["q"]
    axA.text(1.98, mid, f"p={p:.3f}; q={q:.3f}", transform=axA.get_yaxis_transform(), fontsize=7.8, va="center", clip_on=False)
axA.axvline(0.0, color="black", ls=":", lw=0.9)
axA.axvline(R1["M0_full_GEE"]["est"], color=GREY, ls="--", lw=0.9)
axA.set_yticks(ys); axA.set_yticklabels([r[0] for r in rows], fontsize=8)
axA.set_xlim(-0.05, 0.72); axA.set_xticks([0, 0.2, 0.4, 0.6])
axA.tick_params(axis="x", labelsize=8)
axA.set_xlabel("β for CES-D-10 (95% CI), solid vs non-solid cooking fuel", fontsize=8.5)
axA.set_ylim(0.4, 8.3)
for s_ in ["top", "right"]: axA.spines[s_].set_visible(False)
fig.text(0.02, 0.975, "A. Subgroup analyses", fontsize=9.5, fontweight="bold")
fig.text(0.505, 0.945, "Estimate (95% CI)", fontsize=7.8, color=GREY)
fig.text(0.662, 0.945, "Records / participants", fontsize=7.8, color=GREY)
fig.text(0.827, 0.945, "p; q", fontsize=7.8, color=GREY)

axw = fig.add_axes([0.145, 0.075, 0.835, 0.26])
wv = [2011, 2013, 2015, 2018, 2020, 2021]
wl = ["2011", "2013", "2015", "2018", "2020", "2021–2023"]
estw = [R1[f"strat_wave_{w}"]["est"] for w in wv]
sew = [R1[f"strat_wave_{w}"]["se"] for w in wv]
for x, e, s_ in zip(range(6), estw, sew):
    axw.errorbar(x, e, yerr=1.96 * s_, fmt="o", color=NAVY, capsize=2.8, ms=4.2, lw=1.05, zorder=3)
    axw.annotate(f"{e:.3f}", (x, e), xytext=(6, 0), textcoords="offset points", va="center", fontsize=7.8)
axw.axhline(0, color="black", ls=":", lw=0.9)
axw.axhline(R1["M0_full_GEE"]["est"], color=GREY, ls="--", lw=0.9)
axw.set_xticks(range(6)); axw.set_xticklabels(wl, fontsize=8)
axw.set_xlim(-0.35, 5.6); axw.set_ylim(-0.02, 1.25)
axw.set_ylabel("β (95% CI)", fontsize=8.5); axw.set_xlabel("Wave", fontsize=8.5)
axw.tick_params(axis="y", labelsize=8)
axw.set_title(f"B. Wave-specific estimates (exploratory); joint interaction p={sci_tex(R1['interaction_wave']['p'],2)}",
              loc="left", fontsize=9.2, fontweight="bold", pad=4)
for s_ in ["top", "right"]: axw.spines[s_].set_visible(False)
fig.savefig(f"{OUT}/fig3_subgroup_forest.png", dpi=300)
fig.savefig(f"{OUT}/fig3_subgroup_forest.pdf")
plt.close(fig); print("saved fig3")

# ================= Fig S1: DAG =================
fig, ax = plt.subplots(figsize=(7.09, 4.3))
fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.02)
ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")

def bx(x, y, w, h, txt, fs=7.8, fc="#EEF3F8", ec="#4A6FA5", ls="-", tc="#111111"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.0",
                                linewidth=0.9, edgecolor=ec, facecolor=fc, linestyle=ls, zorder=2))
    ax.text(x + w/2, y + h/2, txt, ha="center", va="center", fontsize=fs, color=tc, zorder=3, linespacing=1.18)

def ar(x1, y1, x2, y2, ls="-", col=GREY):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=8, lw=0.8,
                                 color=col, linestyle=ls, zorder=1, shrinkA=0, shrinkB=0))

bx(1, 90, 39, 8, "M0 design/time covariates (adjusted):\ncity, survey wave, interview month", fs=7.8, fc="#F7F7F7", ec="#777777", tc="#333333")
bx(42, 89, 57, 9, "Unmeasured confounders (U): early-life exposures,\narea deprivation, indoor ventilation", fs=7.8, fc="#F7F7F7", ec="#777777", ls=(0, (3, 2)), tc="#333333")

bx(1, 26, 34, 54,
   "Baseline confounders\n(adjusted; measured in 2011)\n\nCore (M0): age, sex,\neducation, urban residence\n\nSES (M1): marital status,\nnon-fuel per-capita consumption\n\nBehaviour (M2): smoking,\nalcohol, BMI\n\nHealth (M3): 12 chronic conditions,\nADL/IADL",
   fs=7.8)
bx(40, 52, 19, 14, "Exposure\nHousehold solid\ncooking fuel", fs=8.0, fc="#E8F1E6", ec=GREEN)
bx(79, 52, 20, 14, "Outcome\nCES-D-10 score /\nCES-D-10 ≥10", fs=8.0, fc="#F6F1E6", ec="#8A6D3B")
bx(42, 6, 30, 18, "Hypothesised mediators\n(not adjusted; unmeasured)\nsystemic inflammation,\noxidative stress,\ncardiopulmonary impairment", fs=7.8, fc="#F7F7F7", ec="#777777", ls=(0, (3, 2)), tc="#333333")

ar(35, 59, 40, 59)             # baseline -> exposure
ar(35, 48, 79, 54)             # baseline -> outcome (below exposure)
ar(39, 92, 49, 66, ls=(0, (3, 2)))   # M0 design/time covariates -> exposure
ar(39, 90, 79, 60, ls=(0, (3, 2)))   # M0 design/time covariates -> outcome
ar(59, 59, 79, 59)             # exposure -> outcome
ar(49, 52, 49, 24, ls=(0, (3, 2)))   # exposure -> mediator
ar(72, 16, 88, 52, ls=(0, (3, 2)))   # mediator -> outcome
ar(52, 89, 52, 66, ls=(0, (3, 2)))   # U -> exposure
ar(89, 89, 89, 66, ls=(0, (3, 2)))   # U -> outcome
fig.savefig(f"{OUT}/figS1_dag.png", dpi=300)
fig.savefig(f"{OUT}/figS1_dag.pdf")
plt.close(fig); print("saved figS1")

# ================= Fig S2: RCS =================
d = pd.read_csv(f"{BASE}/charls_cesd_2011_2023_v4_solid.csv", dtype={"ID12": str})
d = d[d.n_obs_prior >= 1].reset_index(drop=True); d["female"] = (d.sex == 2).astype(float)
base = d[["edu4", "wave", "imonth", "city"]].copy()
for c in ["edu4", "wave", "imonth"]: base[c] = base[c].astype(int)
Xd = pd.get_dummies(base, columns=["edu4", "wave", "imonth", "city"], drop_first=True, dtype=float)
cov = pd.concat([d[["age", "urban", "female", "n_obs_prior"]].astype(float), Xd], axis=1)
x = d.cum_solid_prior.astype(float).values
import patsy, statsmodels.api as sm
Bm = patsy.dmatrix("cr(x, df=3) - 1", {"x": x}); B = np.asarray(Bm)
X = pd.concat([pd.DataFrame(B, columns=["s1", "s2", "s3"]), cov], axis=1)
g = sm.GEE(d.cesd.astype(float).values, X, groups=d.ID12.values, family=sm.families.Gaussian(), cov_struct=Exchangeable()).fit()
names = list(g.params.index)
V = np.asarray(g.cov_params())[np.ix_([names.index(c) for c in ["s1", "s2", "s3"]], [names.index(c) for c in ["s1", "s2", "s3"]])]
beta = g.params[["s1", "s2", "s3"]].values
grid = np.linspace(0, 5, 201)
Bg = np.asarray(patsy.build_design_matrices([Bm.design_info], {"x": grid})[0])
B0 = np.asarray(patsy.build_design_matrices([Bm.design_info], {"x": np.array([0.0])})[0])
D = Bg - B0; pred = D @ beta; se = np.sqrt(np.einsum("ij,jk,ik->i", D, V, D))
lo, hi = pred - 1.96 * se, pred + 1.96 * se
R = json.load(open(f"{BASE}/s4_rcs_results.json"))
fig, ax = plt.subplots(figsize=(7.09, 4.2))
fig.subplots_adjust(left=0.10, right=0.98, top=0.96, bottom=0.17)
ax.fill_between(grid, lo, hi, color=NAVY, alpha=0.16, lw=0, label="95% CI")
ax.plot(grid, pred, color=NAVY, lw=1.8, label="Predicted difference")
ax.axhline(0, color=GREY, lw=0.7, ls=":")
ax.set_xlabel("Number of preceding waves with solid cooking fuel use", fontsize=9)
ax.set_ylabel("Difference in CES-D-10 score", fontsize=9)
ax.set_xlim(0, 5); ax.set_xticks([0, 1, 2, 3, 4, 5])
ax.tick_params(labelsize=8)
ax.text(0.985, 0.10, f"overall p = {sci_tex(R['overall_p'])}\nnon-linearity p = {R['nonlinear_p']:.4f}", ha="right", va="bottom", transform=ax.transAxes, fontsize=8)
ax.text(0.015, 0.96, "n=54,687 records / 15,088 participants", ha="left", va="top", transform=ax.transAxes, fontsize=8, color=GREY)
ax.legend(frameon=False, loc="upper left", fontsize=8, bbox_to_anchor=(0.0, 0.90))
for s in ["top", "right"]: ax.spines[s].set_visible(False)
fig.savefig(f"{OUT}/figS2_rcs.png", dpi=300)
fig.savefig(f"{OUT}/figS2_rcs.pdf")
plt.close(fig); print("saved figS2")
