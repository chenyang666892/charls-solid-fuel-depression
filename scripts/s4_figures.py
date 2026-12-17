# -*- coding: utf-8 -*-
"""S4 主图（3 主图 + DAG 补充图）：300 dpi PNG + PDF"""
import os, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

BASE = os.environ.get("CHARLS_BASE", ".")
OUT = f"{BASE}/manuscript/figures"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
R1 = json.load(open(f"{BASE}/s1_results.json"))
RC = json.load(open(f"{BASE}/s4_cumulative_results.json"))
SUP = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")
def sci(x, nd=1):
    m = f"{x:.{nd}e}"
    mant, ex = m.split("e")
    return f"{mant}×10{str(int(ex)).translate(SUP)}"


def save(fig, stem):
    fig.savefig(f"{OUT}/{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{OUT}/{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print("saved", stem)


# ---------------- Fig 1: flow + solid fuel share ----------------
fig, axes = plt.subplots(1, 2, figsize=(12.0, 6.6), gridspec_kw={"width_ratios": [1.45, 1]})
ax = axes[0]; ax.set_xlim(0, 12); ax.set_ylim(0.3, 13); ax.axis("off")


def box(x, y, w, h, txt, fs=8.2, fc="#f2f6fb", ec="#4a6fa5"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.15",
                                linewidth=1.1, edgecolor=ec, facecolor=fc))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs)


def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=9, lw=1.0, color="#555555"))


box(1.2, 11.6, 9.6, 0.9, "2011 CHARLS respondents: 17,596 persons", fs=8.8)
arrow(6.0, 11.55, 6.0, 11.15)
box(1.2, 10.0, 9.6, 1.05, "Excluded: age unknown 36; age <45 362\n2011 fixed cohort: 17,198 persons; 83,746 person-wave records (2011–2023)", fs=8.3)
arrow(6.0, 9.95, 6.0, 9.55)
box(1.2, 8.45, 9.6, 1.0, "Excluded: missing baseline covariates 141 records\n17,163 persons; 83,605 person-wave records", fs=8.3)
arrow(6.0, 8.4, 6.0, 8.0)
box(1.2, 6.9, 9.6, 1.0, "Excluded: CES-D-10 missing 13,133 records (15.7%)\n16,557 persons; 70,472 person-wave records", fs=8.3)
arrow(6.0, 6.85, 6.0, 6.45)
box(1.2, 5.25, 9.6, 1.1, "Excluded: cooking-fuel missing 880 records\nMain analytic sample: 16,515 persons / 69,592 person-wave records", fs=8.5, fc="#e8f1e6", ec="#2f6b3a")
arrow(3.8, 5.2, 2.5, 4.4)
arrow(8.6, 5.2, 9.3, 4.4)
box(0.2, 2.35, 5.35, 1.95,
    "Cumulative-exposure sample\n>=1 preceding observed wave\n15,088 persons / 54,687 records\n(adjusted for number of prior waves)",
    fs=7.4, fc="#f6f1e6", ec="#8a6d3b")
box(6.45, 2.35, 5.35, 1.95,
    "First-detection sub-cohort\nBaseline CES-D-10 <10 and fuel available: 9,262\n8,480 with >=1 follow-up CES-D-10\n24,104 records; 4,108 first detections",
    fs=6.7, fc="#eef3f8", ec="#4a6fa5")
ax.text(0.2, 0.55, "Exclusions are sequential and applied to person-wave records; persons shown at each step. The main analytic sample is not weighted.",
        fontsize=6.6, color="#555555")
ax.set_title("A. Study population", loc="left", fontsize=10, fontweight="bold")

ax2 = axes[1]
waves = ["2011", "2013", "2015", "2018", "2020", "2021–2023"]
share = [54.2, 46.9, 43.5, 33.1, 28.9, 26.1]
ax2.plot(waves, share, marker="o", color="#2f6b3a", lw=2)
for i, v in enumerate(share):
    ax2.text(i, v + 1.5, f"{v:.1f}", ha="center", fontsize=8)
ax2.set_ylim(0, 62); ax2.set_ylabel("Records with solid cooking fuel (%)")
ax2.set_title("B. Solid cooking fuel use by wave", loc="left", fontsize=10, fontweight="bold")
ax2.tick_params(axis="x", rotation=20)
for s in ["top", "right"]:
    ax2.spines[s].set_visible(False)
plt.tight_layout()
save(fig, "fig1_flow_fuel")

# ---------------- Fig 2: categorical cumulative exposure ----------------
fig, ax = plt.subplots(figsize=(6.6, 4.6))
xs = [0, 1, 2, 3]
labels = ["0\n(reference)", "1", "2", "≥3"]
est = [0.0] + [RC["cat"][c]["est"] for c in ["c1", "c2", "c3"]]
se = [0.0] + [RC["cat"][c]["se"] for c in ["c1", "c2", "c3"]]
ns = [RC["counts"][str(k)] for k in [0, 1, 2, 3]]
for i, x in enumerate(xs):
    if i == 0:
        ax.plot(x, 0, "o", color="#2f4b7c", ms=5)
    else:
        ax.errorbar(x, est[i], yerr=1.96 * se[i], fmt="o", color="#2f4b7c", capsize=3, ms=5)
        ax.text(x + 0.08, est[i], f"{est[i]:.3f} ({est[i]-1.96*se[i]:.3f} to {est[i]+1.96*se[i]:.3f})",
                va="center", fontsize=7)
ax.axhline(0, color="grey", lw=0.8, ls=":")
ax.set_xticks(xs); ax.set_xticklabels(labels)
for i, x in enumerate(xs):
    ax.text(x, -0.11, f"n={ns[i]:,}", ha="center", fontsize=7, color="#555555")
ax.set_xlabel("Number of preceding waves with solid cooking fuel use")
ax.set_ylabel("Difference in CES-D-10 score (95% CI)")
ax.set_ylim(-0.15, 1.15)
ax.text(0.98, 0.97, f"P for trend = {sci(RC['trend']['p'])}\nper-wave β = {RC['trend']['est']:.3f} (95% CI {RC['trend']['ci_low']:.3f}–{RC['trend']['ci_high']:.3f})",
        ha="right", va="top", transform=ax.transAxes, fontsize=7.5)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
plt.tight_layout()
save(fig, "fig2_cumulative_dose")

# ---------------- Fig 3: subgroup forest (A binary subgroups, B waves) ----------------
fig, (ax, axw) = plt.subplots(2, 1, figsize=(7.8, 7.2), gridspec_kw={"height_ratios": [1.55, 1]})
rows = [("Male", "sex", 0.0), ("Female", "sex", 1.0),
        ("Age <60 (2011)", "age60", 0.0), ("Age ≥60 (2011)", "age60", 1.0),
        ("Rural", "urban", 0.0), ("Urban", "urban", 1.0),
        ("South", "north", 0.0), ("North", "north", 1.0)]
pint = {"sex": ("0.664", "0.830"), "age60": ("0.887", "0.887"), "urban": ("0.162", "0.405"), "north": ("0.628", "0.830")}
ys = np.arange(len(rows))[::-1]
for y, (lab, var, lv) in zip(ys, rows):
    key = f"strat_{var}_{lv}" if f"strat_{var}_{lv}" in R1 else f"strat_{var}_{int(lv)}"
    r = R1[key]; b, se = r["est"], r["se"]
    ax.errorbar(b, y, xerr=1.96 * se, fmt="o", color="#2f4b7c", capsize=3, ms=5)
    ax.text(b + 1.96 * se + 0.02, y, f"{b:.3f} ({b-1.96*se:.3f}, {b+1.96*se:.3f}); n={r['n']:,}/{r['N']:,}", va="center", fontsize=6.6)
    ax.text(1.56, y, f"P={pint[var][0]}; q={pint[var][1]}", va="center", fontsize=6.8, ha="right", color="#444")
ax.axvline(0.0, color="black", ls=":", lw=1)
ax.axvline(R1["M0_full_GEE"]["est"], color="grey", ls="--", lw=1)
ax.set_yticks(ys); ax.set_yticklabels([r[0] for r in rows])
ax.set_xlabel("β for CES-D-10 (95% CI), solid vs non-solid cooking fuel\n(dashed: overall β=0.384; dotted: null)")
ax.set_xlim(-0.12, 1.62)
ax.set_title("A. Pre-specified subgroups (interaction P and BH-FDR q; n = records/participants)", loc="left", fontsize=9.0, fontweight="bold")
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
# wave panel
wv = [2011, 2013, 2015, 2018, 2020, 2021]
wl = ["2011", "2013", "2015", "2018", "2020", "2021–2023"]
estw = [R1[f"strat_wave_{w}"]["est"] for w in wv]
sew = [R1[f"strat_wave_{w}"]["se"] for w in wv]
for x, e, s_ in zip(range(6), estw, sew):
    axw.errorbar(x, e, yerr=1.96 * s_, fmt="o", color="#7a4b2f", capsize=3, ms=5)
    axw.text(x + 0.12, e, f"{e:.3f}", va="center", fontsize=7)
axw.axhline(0, color="black", ls=":", lw=1)
axw.axhline(R1["M0_full_GEE"]["est"], color="grey", ls="--", lw=1)
axw.set_xticks(range(6)); axw.set_xticklabels(wl)
axw.set_ylabel("β (95% CI)")
axw.set_xlabel("Wave")
axw.set_title(f"B. Wave-specific estimates (exploratory); joint interaction P={sci(R1['interaction_wave']['p'],2)}", loc="left", fontsize=9.5, fontweight="bold")
for s in ["top", "right"]:
    axw.spines[s].set_visible(False)
plt.tight_layout()
save(fig, "fig3_subgroup_forest")

# ---------------- Fig S1: DAG ----------------
fig, ax = plt.subplots(figsize=(9.5, 6.2))
ax.set_xlim(0, 12); ax.set_ylim(0, 8); ax.axis("off")


def b(x, y, w, h, txt, fs=7.6, fc="#eef3f8", ec="#4a6fa5", ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.12",
                                linewidth=1.1, edgecolor=ec, facecolor=fc, linestyle=ls))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs)


def ar(x1, y1, x2, y2, ls="-", col="#555555"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=9, lw=1.0,
                                 color=col, linestyle=ls))


b(0.15, 4.4, 4.35, 3.3, "Baseline confounders\n(adjusted; measured 2011)\n\nCore (M0): age, sex, education,\nurban residence, city, wave,\ninterview month\n\nSES (M1): marital status,\nnon-fuel per-capita consumption\n\nBehaviour (M2): smoking, alcohol,\nBMI\n\nHealth (M3): 12 chronic conditions,\nADL/IADL", fs=6.9)
b(4.9, 5.9, 2.5, 0.95, "Exposure\nHousehold solid cooking fuel", fs=8.0, fc="#e8f1e6", ec="#2f6b3a")
b(8.7, 5.9, 2.8, 0.95, "Outcome\nCES-D-10 score / CES-D≥10", fs=8.0, fc="#f6f1e6", ec="#8a6d3b")
b(4.7, 2.6, 2.9, 1.05, "Hypothesised mediators\n(not adjusted; unmeasured)\nsystemic inflammation, oxidative\nstress, cardiopulmonary impairment", fs=7.0, fc="#f7f7f7", ec="#777777", ls="--")
ar(4.3, 6.0, 4.9, 6.35)      # conf -> exposure
ar(4.3, 5.1, 8.7, 6.2)       # conf -> outcome
ar(7.4, 6.37, 8.7, 6.37)     # exposure -> outcome
ar(6.15, 5.9, 6.15, 3.65, ls="--")   # exposure -> mediator
ar(6.7, 3.65, 9.2, 5.9, ls="--")     # mediator -> outcome
b(4.55, 7.15, 4.4, 0.62, "Unmeasured confounders (U): early-life exposures,\narea deprivation, indoor ventilation", fs=6.4, fc="#f7f7f7", ec="#777777", ls="--")
ar(5.8, 7.15, 5.8, 6.87, ls="--")
ar(7.9, 7.15, 9.0, 6.88, ls="--")
ax.set_title("Supplementary Fig. S1. Directed acyclic graph (DAG) for the adjustment set", loc="left", fontsize=10, fontweight="bold")
ax.text(0.15, 0.20, "Adjustment sets M0–M3 are defined by this DAG; hypothesised mediators are not adjusted for (to avoid overadjustment).\nDashed arrows = hypothesised, not measured. Chronic conditions/ADL-IADL were treated as confounders; cardiopulmonary impairment was a hypothesised mediator.",
        fontsize=6.8, color="#555555")
plt.tight_layout()
save(fig, "figS1_dag")

# ---------------- Fig S2: RCS (copy from make_figures output) ----------------
import shutil
src = f"{OUT}/fig2_rcs.png"
if os.path.exists(src):
    shutil.copy(src, f"{OUT}/figS2_rcs.png")
    # pdf from png not needed; create from existing if possible
    print("copied figS2_rcs.png")
else:
    print("WARN: fig2_rcs.png not found")
print("done")
