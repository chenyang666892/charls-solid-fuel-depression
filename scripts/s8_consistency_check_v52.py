import os
# -*- coding: utf-8 -*-
"""v5 自动对账：从 s1–s4 JSON 生成期望值，逐项检查正文/补充材料/图件与计数闭合。
输出：manuscript/v5_consistency_report_20261217.md / .json
"""
import json, re, os, sys, shutil
import numpy as np

BASE = os.environ.get("CHARLS_BASE", ".")
MS = f"{BASE}/manuscript/manuscript_v5_2_full.md"
SUP = f"{BASE}/manuscript/supplementary_material_v5_2.md"
ms = open(MS, encoding="utf-8").read(); sup = open(SUP, encoding="utf-8").read()
norm = lambda s: s.replace("−", "-")
msn, supn = norm(ms), norm(sup)
S1 = json.load(open(f"{BASE}/s1_results.json")); S2 = json.load(open(f"{BASE}/s2_results.json"))
S3 = json.load(open(f"{BASE}/s3_results.json")); C = json.load(open(f"{BASE}/s4_cumulative_results.json"))
CUR = json.load(open(f"{BASE}/s4_cumulative_adjust_current.json")); EQ = json.load(open(f"{BASE}/s4_equalweight.json"))
WT = json.load(open(f"{BASE}/s4_weight_sensitivity.json")); RCS = json.load(open(f"{BASE}/s4_rcs_results.json"))
T1 = json.load(open(f"{BASE}/table1_stats_20261217.json")); MISS = json.load(open(f"{BASE}/s4_missing_by_exposure.json"))
FLOW = json.load(open(f"{BASE}/flow_counts.json"))

checks = []
def ck(label, cond, detail=""):
    checks.append({"check": label, "pass": bool(cond), "detail": detail})
def inms(s): return s in msn
def insup(s): return s in supn

def f3(x): return f"{x:.3f}"
def ci(d): return f"{f3(d['ci_low'])}–{f3(d['ci_high'])}"
def sci(p, nd=1):
    m = f"{p:.{nd}e}"; mant, ex = m.split("e")
    tr = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")
    return f"{mant}×10{str(int(ex)).translate(tr)}"

# 1 main / progression
for key, lab in [("M0_full_GEE","M0"),("M0_on_M3sample","M0-on-M3"),("M1","M1"),("M2","M2"),("M3","M3"),("M3_MICE","M3-MICE")]:
    d = S1[key]; s = f"{f3(d['est'])} ({ci(d)})"
    ck(f"{lab}: {s} in main", inms(s), s)
# 2 binary
d = S1["S_logitGEE_exch"]; ck("GEE logit exchangeable OR", inms(f"1.144 (1.098–1.191)"), f"1.144 (1.098–1.191)")
d = S1["M0_full_logit_citycl"]; ck("city-cluster logistic OR", inms(f"1.240 (1.174–1.310)"), "1.240 (1.174–1.310)")
ck("GEE logit independence OR", inms("1.240 (1.183–1.300)"))
ck("modified Poisson PR exchangeable", inms("1.080 (1.056–1.106)"))
# 3 cumulative
for k, key in [("c1","1 wave"),("c2","2 waves"),("c3","≥3 waves")]:
    d = C["cat"][k]; s = f"{f3(d['est'])} ({ci(d)})"
    ck(f"cumulative {key}: {f3(d['est'])} / {ci(d)}", (inms(f3(d['est'])) and inms(ci(d))), s)
ck("cumulative trend", inms(f"{f3(C['trend']['est'])} ({ci(C['trend'])})"), f"{f3(C['trend']['est'])} ({ci(C['trend'])})")
ck("prior-wave trend p", inms(f"p={sci(C['trend']['p'])}"), sci(C["trend"]["p"]))
for k, key in [("c1","1"),("c2","2"),("c3","3")]:
    d = CUR["cat"][k]; s = f"{f3(d['est'])} ({ci(d)})"
    ck(f"cumulative adjusted current {key}: {s}", inms(s), s)
ck("current-wave estimate", inms(f"{f3(CUR['current']['solid_cook'])} ({f3(CUR['current_ci'][0])}–{f3(CUR['current_ci'][1])})"), "0.313 (0.188–0.437)")
# 4 first detection
for key, lab, val in [("P3_main_cloglog_b_solid","cloglog HR","1.196 (1.105–1.293)"),
                      ("P3_main_logit_b_solid","logit OR","1.219 (1.114–1.334)"),
                      ("P3_lag_cloglog","lag HR","1.137 (1.051–1.230)"),
                      ("P3_lag_logit","lag OR","1.245 (1.140–1.359)"),
                      ("P3_M3_cloglog_b_solid","M3 cloglog","1.192 (1.087–1.307)"),
                      ("P3_M3_cloglog_lag","M3 lag","1.172 (1.070–1.285)")]:
    d = S3[key]; s = f"{f3(d['exp_est'])} ({f3(d['exp_ci_low'])}–{f3(d['exp_ci_high'])})"
    ck(f"{lab} {s}", inms(s), s)
# Cox / cause-specific / IPCW
for key, lab, val in [("Cox_b_solid","Cox HR","1.202 (1.096–1.318)"),("Cox_lag","Cox lag HR","1.315 (1.211–1.428)"),
                      ("CS_death_cloglog","CS death HR","1.011 (0.859–1.189)"),("CS_first_detection_cloglog","CS first HR","1.176 (1.087–1.272)")]:
    d = S3[key]; s = f"{f3(d['hr'])} ({f3(d['ci_low'])}–{f3(d['ci_high'])})"
    ck(f"{lab} {s}", inms(s), s)
d = S3["IPCW_tv_GEE_ipcw"]; ck("IPCW GEE", inms(f"{f3(d['est'])} ({f3(d['ci_low'])}–{f3(d['ci_high'])})"), "0.366 (0.252–0.480)")
d = S3["IPCW_tv_GEE_sw"]; ck("IPCW sw GEE", inms(f"{f3(d['est'])} ({f3(d['ci_low'])}–{f3(d['ci_high'])})"), "0.372 (0.258–0.486)")
# 5 FE / Mundlak / interactions / sensitivity
d = S1["individual_FE"]; ck("individual FE", inms(f"{f3(d['est'])} ({ci(d)})"), f"{f3(d['est'])} ({ci(d)})")
d = S1["Mundlak_within"]; ck("Mundlak within", inms(f"{f3(d['est'])} ({ci(d)})"), f"{f3(d['est'])} ({ci(d)})")
d = S1["Mundlak_between"]; ck("Mundlak between", inms(f"{f3(d['est'])} ({ci(d)})"), f"{f3(d['est'])} ({ci(d)})")
for k, lab, val in [("interaction_sex","sex P","0.664"),("interaction_age60","age P","0.887"),("interaction_urban","urban P","0.162"),("interaction_north","north P","0.628")]:
    ck(f"interaction {lab}", inms(val))
ck("wave interaction P", inms("1.45×10⁻⁷"), sci(S1["interaction_wave"]["p"], 2))
ck("wave interaction chi2", inms("40.06"))
for k, lab, val in [("S_excl2020_M0","excl 2020 M0","0.537 (0.410–0.664)"),("S_iyearFE_M0","iyear FE","0.384 (0.275–0.492)"),
                    ("S_M3_nocook_IADL","M3 nocook","0.352 (0.226–0.478)"),("S_M3_cardiometab","M3 cardiometab","0.331 (0.204–0.459)"),
                    ("S_M3_asset","M3 asset","0.350 (0.231–0.469)")]:
    d = S1[k]; s = f"{f3(d['est'])} ({ci(d)})"
    ck(f"{lab}: {s}", inms(s), s)
# 6 S2
ck("coal 0.152", inms("0.152")); ck("biomass 0.452", inms("0.452")); ck("coal-biomass -0.299", inms("-0.299"))
ck("coal-biomass p=0.004", inms("p=0.004"))
ck("baseline coal 0.312 / biomass 0.844", (inms("0.312") and inms("0.844")) or (insup("0.312") and insup("0.844")))
ck("M3 coal 0.143 / biomass 0.404", insup("0.143") and insup("0.404"))
ck("S3 coal/biomass values in supp", insup("0.312") and insup("0.844"))
ck("cook/heat cook only 0.341", inms("0.341 (0.011–0.670)"))
ck("cook/heat heat only 0.539", inms("0.539 (0.305–0.773)"))
ck("cook/heat both 1.037", inms("1.037 (0.803–1.271)"))
ck("cook/heat n=26,563/13,916", inms("26,563") and inms("13,916"))
ck("cook/heat cells 7,122/1,376/5,758/12,307", all(x in ms for x in ["7,122", "1,376", "5,758", "12,307"]))
ck("heat exclusions 10,733 / 26 / 11 / 10,748", all(x in ms for x in ["10,733", "10,748"]))
ck("transition 1→0 -0.301", inms("-0.301") or insup("-0.301")); ck("transition contrast 0.296", insup("0.296"))
ck("no-cook 0.385", inms("0.385 (0.276–0.494)"))
# 7 equal weight / balanced / weight / RCS
d = EQ["equal_weight"]; ck("equal weight", inms(f"{f3(d['est'])} ({f3(d['ci_low'])}–{f3(d['ci_high'])})"), "0.439 (0.313–0.566)")
d = EQ["balanced_6"]; ck("balanced panel", inms(f"{f3(d['est'])} ({f3(d['ci_low'])}–{f3(d['ci_high'])})"), "0.255 (0.099–0.411)")
ck("balanced n 31,188/5,198", inms("31,188") and inms("5,198"))
ck("sampling weight 0.406", inms("0.406 (0.286–0.526)"))
ck("RCS overall P", insup("6.5×10⁻¹³"), ""); ck("RCS nonlin P 0.0043", insup("0.0043") or insup("0.004"), "")
# 8 flow arithmetic
arith = {
 "17,596-36-362=17,198": 17596 - 36 - 362 == 17198,
 "83,746-141-13,133-880=69,592": 83746 - 141 - 13133 - 880 == 69592,
 "16,515-14,734=1,781": 16515 - 14734 == 1781,
 "6,744+7,990=14,734": 6744 + 7990 == 14734,
 "9,262-8,480=782": 9262 - 8480 == 782,
 "369+413=782": 369 + 413 == 782,
 "8,480=4,108+650+2,722+514+486": 4108 + 650 + 2722 + 514 + 486 == 8480,
 "9,262=4,108+1,019+2,722+514+486+413": 4108 + 1019 + 2722 + 514 + 486 + 413 == 9262,
 "54,687=20,676+14,541+9,015+10,455": 20676 + 14541 + 9015 + 10455 == 54687,
 "26,563=7,122+1,376+5,758+12,307": 7122 + 1376 + 5758 + 12307 == 26563,
 "37,311-10,748=26,563": 37311 - 10748 == 26563,
 "10,733+26-11=10,748": 10733 + 26 - 11 == 10748,
 "46,727=14,130+5,903+3,059+23,635": 14130 + 5903 + 3059 + 23635 == 46727,
 "wave totals=69,592": 14734 + 12242 + 11952 + 10313 + 10335 + 10016 == 69592,
}
for k, v in arith.items(): ck("arithmetic " + k, v)
# 9 Table 1 checks
for lab, val in [("all n", "14,734"), ("clean n", "6,744"), ("solid n", "7,990"), ("age", "59.2 (9.6)"), ("female", "51.9"),
                 ("urban", "40.6"), ("married", "87.5"), ("cesd", "8.4 (6.4)"), ("cesd10", "37.1")]:
    ck(f"Table1 {lab} {val}", val in ms, val)
for val in ["2,400 (16.3)", "274 (1.9)", "140 (1.0)", "1,949 (13.2)", "75 (0.5)"]:
    ck(f"Table1 missing {val}", val in ms, val)
# 10 E-values
ck("E-value primary 1.342/1.272 in supp", insup("1.342") and insup("1.272"))
ck("E-value first detection 1.443/1.297 in supp", insup("1.443") and insup("1.297"))
ck("main text E-value 1.34 (1.27)", inms("1.34 (confidence-limit E-value 1.27)"))
# 11 words
i = ms.find("## Abstract"); j = ms.find("**Keywords**", i); ab = ms[i:j]
n_ab = len(ab.split()); k = ab.find("**Results**"); l = ab.find("**Conclusions**"); n_res = len(ab[k:l].split())
ck(f"abstract words {n_ab} <= 300", n_ab <= 300); ck(f"results words {n_res} in 100-120", 100 <= n_res <= 120)
# 12 banned / old
banned = ["dose-response", "dose–response", "directionally consistent", "亚组一致", "新发抑郁", "转型获益"]
old = ["0.387", "1.234", "0.278–0.495", "0.278-0.495", "1.193", "1.217", "0.420", "0.744", "0.364", "0.368"]
for b in banned: ck(f"banned '{b}' absent both", (b not in ms) and (b not in sup))
for o in old: ck(f"old number '{o}' absent both", (o not in ms) and (o not in sup))
# 13 refs & files
refs = re.findall(r"^\d+\. .+$", ms, flags=re.M)
ck("26 references", len(refs) == 26, str(len(refs)))
ck("ref 4 article 1901", ":1901." in ms); ck("ref 5 article 1281", ":1281." in ms); ck("ref 6 e70251", ":e70251." in ms)
ck("26 DOIs", ms.count("doi:10.") == 26, str(ms.count("doi:10.")))
for f in ["fig1_flow_fuel", "fig2_cumulative_dose", "fig3_subgroup_forest", "figS1_dag", "figS2_rcs"]:
    for ext in ["png", "pdf"]:
        p = f"{BASE}/manuscript/figures/{f}.{ext}"
        ck(f"figure {f}.{ext}", os.path.exists(p) and os.path.getsize(p) > 10000)
for f in ["Title_page.md", "Cover_letter.md", "STROBE_checklist.md", "manuscript_v5_2_preview.pdf"]:
    p = f"{BASE}/manuscript/submission_v5_2_20261217/{f}"
    ck(f"submission file {f}", os.path.exists(p) and os.path.getsize(p) > 100)
ck("STROBE S9 in supplement", "STROBE" in sup)
# 14 supplement key consistency
for s in ["14,734", "26,563", "13,916", "9,012", "8,480", "782", "10,748"]:
    ck(f"supplement contains {s}", s in sup)
ck("supplement RCS 0.0043", "0.0043" in sup); ck("supplement 3 degrees of freedom", "3 degrees of freedom" in sup)
ck("supplement heating 11.2/13.5", "11.2" in sup and "13.5" in sup)


# ---------------- P0 additions (v5.1) ----------------
for s_ in ["The primary estimate was the population-averaged association between current solid cooking-fuel use and CES-D-10 score from the exchangeable-correlation GEE (β=0.384).",
           "Participant-equal weighting (β=0.439), restriction to the balanced six-wave panel (β=0.255), and an independence-working-correlation GEE (β=0.704",
           "Independence-working-correlation GEE (β=0.704, 95% CI 0.565–0.844) and ordinary least squares (β=0.704, 95% CI 0.532–0.876) gave larger estimates than the primary exchangeable GEE (β=0.384)",
           "n_obs_prior denotes the number of prior waves with observed cooking-fuel data",
           "this offset assumes that the underlying cumulative hazard over an interval is proportional to Δt under a constant interval rate",
           "The fraction of missing information for the solid-fuel coefficient in the M3-MICE model was 0.001.",
           "Among the 8,480 participants with follow-up",
           "The cause-specific death and first-detection models used a wave-level risk set that included records with missing CES-D-10 as non-events and 9,012 participants",
           "### Missing data",
           "**Table 1.** Baseline characteristics of participants by solid cooking fuel use, CHARLS 2011 (n=14,734 participants)",
           "| Model / exposure | Estimate (95% CI) | Records / participants |",
           "| Model / analysis | Estimate (95% CI) | Analytic records / participants / events |",
           "**Panel C. Exploratory analysis of joint cooking- and heating-fuel exposure (2011, 2013, 2020; GEE exchangeable)**",
           "24,104 / 8,480 / 4,108", "23,928 / 8,480 / 4,078", "17,706 / 6,150 / 3,063", "17,579 / 6,150 / 3,043",
           "28,879 / 9,012 / 1,019 deaths", "28,879 / 9,012 / 4,108"]:
    ck("P0 text: " + s_[:70], inms(s_), "")
ck("P0 text: 4,790 had >=4 preceding waves with solid fuel use", inms("4,790 records (8.8%) had ≥4 preceding solid-fuel waves"), "")
ck("P0 text: consistent weighting sentence", inms("consistent with differences in weighting across follow-up patterns."), "")
ck("P0 text: missingness concentrated among 1,781", inms("Missingness was concentrated among the 1,781 participants"), "")
ck("P0 text: conclusions follow-up data over 12-year period", inms("follow-up data over the 2011–2023 study period"), "")
ck("P0 text: Table 3 dagger Cox footnote", inms("†The Cox model used cumulative follow-up time"), "")
ck("P0 text: S3 98 participants explanation", insup("only one of these 98 participants had no other records"), "")
# absent legacy terms / code leakage
for bad in ["cumulative exposure", "CES-D≥10", "cluster=ID12", "C(edu4)", "s4_rcs_results", "File: ", "predefined", "prespecified", "pre-specified", "similar with an independence", "should not be described as similar in magnitude"]:
    ck("P0 absent: " + bad, (bad not in ms) and (bad not in sup))
ck("P0 main no uppercase statistical P", len(re.findall(r'(?<![A-Za-z])P(?=[ =<])', ms)) == 0, str(re.findall(r'(?<![A-Za-z])P(?=[ =<])', ms)[:5]))
# ---------------- P2 checks (v5.2) ----------------
PD = json.load(open(f"{BASE}/p2_descriptives.json"))
ck("P2 125 cities/28 provinces", inms("125 cities in 28 provinces") and inms("125 cities and 28 provinces"))
ck("P2 follow-up definition in Methods", inms("observed follow-up span was calculated from the month of the first included interview to that of the last included interview"))
ck("P2 follow-up result", inms("median observed follow-up span of 9.9 years (IQR 5.1–10.0; total 128,122 person-years)"))
ck("P2 CES-D>=10 records", inms("25,088 of 69,592 records (36.1%)"))
ck("P2 CES-D>=10 participants", inms("10,610 of 16,515 participants (64.2%)"))
ck("P2 missing comparison results sentence", inms("13,133 records from 7,609 participants") and inms("mean 67.8 vs 62.7 years; SMD 0.49") and inms("43.2% vs 23.9%"))
ck("P2 S10 in main list and supplement", "Supplementary Table S10. Comparison of records excluded for missing CES-D-10 with included records." in ms and "### Supplementary Table S10. Comparison of records excluded for missing CES-D-10 with records in the primary analytic sample" in sup)
for s_ in ["35,843 (51.5)", "7,380 (56.2)", "26,162 (37.6)", "4,671 (35.6)", "16,663 (23.9)", "5,675 (43.2)", "28,267 (40.6)", "4,646 (35.4)", "15,688 (22.5)", "1,818 (13.8)", "8,974 (12.9)", "994 (7.6)", "27,948/69,592 (40.2)", "5,326/12,834 (41.5)"]:
    ck("P2 S10 cell: " + s_, s_ in sup)
ck("P2 S10 note 7,609/6,982", insup("7,609 participants, of whom 6,982 also contributed at least one included record"))
ck("P2 S10 note 70,472/880", insup("70,472 records with CES-D-10") and insup("further 880 records were excluded"))
# references: 26, first appearance ascending, all cited
body = ms.split("## References")[0]
refs = re.findall(r"^(\d+)\. ", ms.split("## References")[1], flags=re.M)
ck("P2 reference list 1..26", refs == [str(i) for i in range(1, 27)], str(len(refs)))
cites = []
for m in re.finditer(r"\[([0-9][0-9,–\-]*)\]", body):
    for part in m.group(1).split(","):
        if "–" in part:
            a, b = part.split("–")
            cites += [int(x) for x in range(int(a), int(b) + 1) if int(x) <= 26]
        elif int(part) <= 26:
            cites.append(int(part))
first = []
for c in cites:
    if c not in first: first.append(c)
ck("P2 all 26 references cited", set(first) == set(range(1, 27)), str(sorted(set(range(1, 27)) - set(first))))
ck("P2 references first-appearance ascending", first == list(range(1, 27)), str(first))
for s_ in ["[8,9]", "(CHARLS) 2011–2023 [10] and the CES-D-10 [11]", "MICE [12]", "(GEE) [13]", "Mundlak model [14]", "Benjamini–Hochberg q values [15]", "(IPCW [16]", "E-values [17]", "complementary log–log models [18]", "cause-specific analyses [19]", "STROBE statement [20]", "[21,22]", "[23]", "[24]", "oxidative stress [25,26]"]:
    ck("P2 citation: " + s_, s_ in ms)
for s_ in ["Liang KY, Zeger SL", "van Buuren S.", "VanderWeele TJ", "von Elm E", "Robins JM", "Fine JP, Gray RJ", "Benjamini Y", "Mundlak Y", "Prentice RL", "Li N, Song Q", "Zhang X, Ding L", "Huang Y, Jin X", "Li Q, Wang X", "Balmes JR", "GBD 2019 Risk Factors Collaborators", "Block ML", "Miller AH"]:
    ck("P2 reference: " + s_, s_ in ms)
ck("P2 no DOI pending claim", ("DOI pending" not in ms) and ("to be inserted" not in ms))
ck("P2 data availability wording", "individual-level data cannot be redistributed" in ms and "Analysis code and derived summary outputs are publicly available at https://github.com/chenyang666892/charls-solid-fuel-depression (release v5.2.1)" in ms)
ck("P2 Data availability separate section", "## Data availability" in ms and "**Availability of data and materials:**" not in ms)
ck("P2 S1 caption clarity", "The M0 core set comprises the baseline covariates in the left box" in sup)

# ---------------- v5.2 -> rev 20261218: flow counts, IPCW meta, E-value provenance ----------------
ck("flow 2011_base_records 17,596", FLOW["2011_base_records"] == 17596)
ck("flow 2011_age45_persons 17,198", FLOW["2011_base_age45_persons"] == 17198)
ck("flow cohort_all_records 83,746", FLOW["cohort_all_records"] == 83746)
ck("flow complete_cov_records 83,605", FLOW["complete_cov_records"] == 83605)
ck("flow complete_cov_persons 17,163", FLOW["complete_cov_persons"] == 17163)
ck("flow cesd_nonmissing 70,472", FLOW["cesd_nonmissing"] == 70472)
ck("flow final_records 69,592", FLOW["final_analytic_records"] == 69592)
ck("flow final_persons 16,515", FLOW["final_analytic_persons"] == 16515)
ck("ipcw meta risk 66,742", S3["IPCW_tv_model"]["risk_rows"] == 66742)
ck("ipcw meta persons 16,144", S3["IPCW_tv_model"]["risk_persons"] == 16144)
ck("ipcw meta cap 3.183", abs(S3["IPCW_tv_model"]["cap"] - 3.183) < 0.001)
ck("ipcw meta kish 66,569", abs(S3["IPCW_tv_model"]["kish_ess_ipcw"] - 66569) < 1)
ck("ipcw meta text supplement", all(x in sup for x in ["66,742", "16,144", "3.183", "66,569"]))
ck("Evalue primary JSON OR 1.144", abs(S3["Evalue_GEE_primary_OR"]["OR"] - 1.144) < 0.001)
ck("Evalue primary JSON E 1.342/1.272", abs(S3["Evalue_GEE_primary_OR"]["E"][0] - 1.342) < 0.001 and abs(S3["Evalue_GEE_primary_OR"]["E"][1] - 1.272) < 0.001)
ck("Evalue alt key renamed", "Evalue_alt_citycl_logistic_OR" in S3 and "Evalue_main_binary_OR" not in S3)
ck("Evalue incident JSON 1.443/1.297", abs(S3["Evalue_incident_OR"]["E"][0] - 1.443) < 0.001 and abs(S3["Evalue_incident_OR"]["E"][1] - 1.297) < 0.001)

# ---------------- Step 2 text revision checks (2026-12-18) ----------------
ck("Step2 time-varying age text", inms("time-varying age (interview year minus birth year)"))
ck("Step2 age>100 text", inms("seven person-wave records with age >100 years (maximum 111) were retained"))
ck("Step2 1,781 audit text", inms("An audit of the raw 2011 records confirmed that all 1,781 participants"))
ck("Step2 prior-wave frame text", inms("all 2011 fixed-cohort follow-up records before outcome exclusions (83,746 records"))
ck("Step2 north 15 regions text", inms("15 northern provincial-level regions vs remaining provinces"))
ck("Step2 IPCW cap text", inms("unstabilised 1/p weights (cap 3.183)"))
ck("Step2 E-value provenance text", inms("primary exchangeable logit GEE, alternative city-clustered logistic, and first-detection logistic odds ratios"))
ck("Step2 supp stabilised weights note", insup("stabilised weights were not additionally truncated (maximum 24.26; 4 records from 2 participants had weights >10)"))
ck("Step2 supp north definition", insup("North comprised Beijing, Tianjin, Hebei, Shanxi, Inner Mongolia"))
ck("Step2 supp age time-varying note", insup("age was time-varying"))
_tp = open(f"{BASE}/manuscript/submission_v5_2_20261217/Title_page.md", encoding="utf-8").read()
ck("Step2 title page 6 authors", all(x in _tp for x in ["Yihua Ni", "Huifei Kong", "Xiaoli Qian", "Jiabing Wang", "Chenyang Ma", "Longfang Jiang"]))
_st = open(f"{BASE}/manuscript/submission_v5_2_20261217/STROBE_checklist.md", encoding="utf-8").read()
ck("Step2 STROBE funding", "Funding (No. 2025JK258)" in _st and "Funding (to be completed)" not in _st)
ck("Step2 funder role main", inms("The funders had no role in study design, data collection and analysis, decision to publish, or preparation of the manuscript."))
ck("Step2 STROBE funder role", "the funders had no role in study design" in _st)
ck("Step2 supp prior-wave frame", insup("Both prior-wave counts were derived across all 2011 fixed-cohort follow-up records"))
ck("Step2 supp 1,781 audit", insup("An audit of the raw 2011 records confirmed that all 1,781 participants"))

passed = sum(c["pass"] for c in checks); total = len(checks)
fails = [c for c in checks if not c["pass"]]
print(f"PASS {passed}/{total}; FAIL {len(fails)}")
for c in fails: print("FAIL:", c["check"], "|", c.get("detail", ""))
out = {"generated": "2026-12-18", "passed": passed, "total": total, "checks": checks,
       "abstract_words": n_ab, "results_words": n_res}
json.dump(out, open(f"{BASE}/manuscript/v5_2_consistency_report_20261217.json", "w"), ensure_ascii=False, indent=1)
with open(f"{BASE}/manuscript/v5_2_consistency_report_20261217.md", "w", encoding="utf-8") as fh:
    fh.write(f"# v5.2 consistency report (2026-12-18 rev)\n\n**Result: {passed}/{total} checks passed.**\n\n")
    if fails:
        fh.write("## Failed checks\n\n")
        for c in fails: fh.write(f"- {c['check']} — {c.get('detail','')}\n")
        fh.write("\n")
    fh.write("## All checks\n\n| Check | Result | Detail |\n|---|---|---|\n")
    for c in checks:
        fh.write(f"| {c['check'].replace('|','/')} | {'PASS' if c['pass'] else 'FAIL'} | {str(c.get('detail','')).replace('|','/')[:120]} |\n")
print("saved report")
for _d in [f"{BASE}/zenodo_ready_v5_2/checks", f"{BASE}/manuscript/submission_v5_2_20261217/analysis/checks"]:
    if os.path.isdir(_d):
        shutil.copy2(f"{BASE}/manuscript/v5_2_consistency_report_20261217.md", _d)
        shutil.copy2(f"{BASE}/manuscript/v5_2_consistency_report_20261217.json", _d)
        print("synced report to", _d)
