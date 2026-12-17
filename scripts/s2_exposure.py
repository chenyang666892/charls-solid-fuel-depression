# -*- coding: utf-8 -*-
"""S2 暴露细化（2026-12-17）
按 Gemini-4-Neon 指导 (R05) + GPT-6-Sol 监督修订 (R06)：
 1) 煤 vs 生物质：时变 clean(参照)/coal/biomass（不做饭 8/9 在此模型中置缺失并报告），
    全样本 M0、2011 基线暴露、M3 CCA；Wald β_coal=β_biomass；差值 coal−biomass（协方差算 SE/CI）
 2) 做饭×取暖（仅 2011/2013/2020；2015/2018 不填补）：四类联合（均清洁参照/仅做饭/仅取暖/二者皆固体），
    排除「不做饭」与「不取暖/其他」并报告；敏感性=双主效应 + 交互项（先报格 n）
 3) 燃料转型：相邻波转换事件式 GEE（1→1 参照；1→0；0→1；0→0），t−1 CES-D + t−1 age + M0 协变量 + 波次/月 FE；
    对比 1→0 vs 1→1 = β(1→0)；0→1 vs 0→0 = β(0→1) − β(0→0)（协方差）；
    敏感性：2011→2013 四类 OLS（城市聚类稳健 SE）
 4) 不做饭敏感性：剔 110 条 cook_code 8/9 重跑 M0，报相对 0.3841 变化
所有设计矩阵记录 has_const / rank_full；不替换主估计 0.3841。
输出：s2_results.json
"""
import os
import json, warnings, time
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.genmod.cov_struct import Exchangeable
from statsmodels.genmod.families import Gaussian

warnings.filterwarnings("ignore")
BASE = os.environ.get("CHARLS_BASE", ".")
OUT = f"{BASE}/s2_results.json"
R = {}
t0 = time.time()

d = pd.read_csv(f"{BASE}/charls_cesd_2011_2023_v4_solid.csv", dtype={"ID12": str})
ce = pd.read_csv(f"{BASE}/v4_cov_extra.csv", dtype={"ID12": str})
d = d.merge(ce, on="ID12", how="left", validate="many_to_one")
d["female"] = (pd.to_numeric(d["sex"], errors="coerce") == 2).astype(float)
d = d.sort_values(["ID12", "wave"]).reset_index(drop=True)

# classifications
d["cook_cat"] = np.select(
    [d.cook_code == 1, d.cook_code == 6,
     d.cook_code.isin([2, 3, 4, 5]) | ((d.wave >= 2020) & (d.cook_code == 7)),
     ((d.wave == 2018) & (d.cook_code == 8)) | ((d.wave >= 2020) & (d.cook_code == 9))],
    ["coal", "biomass", "clean", "nocook"], default="missing")  # 2011–2015 的 7=other→missing；2020+ 7=solar→clean
d["heat_cat"] = np.select(
    [d.heat_code.isin([2, 6]), d.heat_code.isin([1, 3, 4, 5]), d.heat_code == 8],
    ["solid", "clean", "noheat"], default="other_or_missing")
R["code_counts"] = {
    "cook_cat_by_wave": pd.crosstab(d.wave, d.cook_cat).to_dict(),
    "nocook_by_wave": d[d.cook_cat == "nocook"].groupby("wave").size().to_dict(),
    "nocook_total": int((d.cook_cat == "nocook").sum()),
    "nocook_persons": int(d.loc[d.cook_cat == "nocook", "ID12"].nunique()),
    "heat_cat_by_wave": pd.crosstab(d.wave, d.heat_cat).to_dict(),
}
print("nocook", R["code_counts"]["nocook_by_wave"], R["code_counts"]["nocook_total"], "persons", R["code_counts"]["nocook_persons"])


def cat_dum(df, col, prefix, ref=None):
    s = df[col]
    vals = sorted(pd.Series(s.dropna().unique()).tolist())
    cats = [v for v in vals if v != ref] if ref is not None else vals[1:]
    return pd.DataFrame({f"{prefix}_{v}": (s == v).astype(float) for v in cats}, index=df.index)


def covar_matrix(df, covset=None, extra=None):
    parts = [df[["age", "female", "urban"]].astype(float), cat_dum(df, "edu4", "edu4"),
             cat_dum(df, "wave", "wave"), cat_dum(df, "imonth", "imonth"), cat_dum(df, "city", "city")]
    if covset == "M3":
        parts += [df[["married_2011"]].astype(float), cat_dum(df, "pce_q5", "pce", ref=1),
                  cat_dum(df, "smoking_3cat", "smoke", ref=0), cat_dum(df, "alcohol_3cat", "alcohol", ref=0),
                  cat_dum(df, "bmi_cat4", "bmi", ref=2), cat_dum(df, "comorb12_cat", "comorb", ref=0),
                  df[["adl_iadl_any"]].astype(float)]
    if extra is not None:
        parts += [df[[c]].astype(float) for c in extra]
    X = pd.concat(parts, axis=1)
    X = X.loc[:, [c for c in X.columns if X[c].nunique() > 1]]
    return sm.add_constant(X, has_constant="add")


def fit_gee(df, exp_cols, covset=None, extra=None, cluster="ID12"):
    X = pd.concat([df[exp_cols].astype(float), covar_matrix(df, covset, extra)], axis=1)
    y = df["cesd"].astype(float).values
    assert np.isfinite(X.values).all()
    rank = int(np.linalg.matrix_rank(X.values))
    m = sm.GEE(y, X, groups=df[cluster].values, family=Gaussian(), cov_struct=Exchangeable()).fit()
    meta = {"n": int(len(df)), "N": int(df["ID12"].nunique()), "n_cols": int(X.shape[1]), "rank": rank,
            "rank_full": bool(rank == X.shape[1]), "has_const": bool("const" in X.columns)}
    return m, meta


def rec(name, m, meta, var=None, note=""):
    out = {k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in meta.items()}
    if var is not None:
        out.update({"est": float(m.params[var]), "se": float(m.bse[var]),
                    "ci_low": float(m.conf_int().loc[var, 0]) if isinstance(m.conf_int(), pd.DataFrame) else float(m.conf_int().loc[var][0]),
                    "ci_high": float(m.conf_int().loc[var, 1]) if isinstance(m.conf_int(), pd.DataFrame) else float(m.conf_int().loc[var][1]),
                    "p": float(m.pvalues[var])})
        print(f"{name:32s} {var:20s} {out['est']:.4f} ({out['ci_low']:.4f}-{out['ci_high']:.4f}) SE={out['se']:.4f} p={out['p']:.3g} n={meta['n']} N={meta['N']} full={meta['rank_full']}")
    if note:
        out["note"] = note
    R[name] = out
    return out


# ---------------- 1) coal vs biomass ----------------
print("\n== 1) coal vs biomass ==")
c3 = d[d.cook_cat.isin(["clean", "coal", "biomass"])].copy()
c3["coal"] = (c3.cook_cat == "coal").astype(float)
c3["biomass"] = (c3.cook_cat == "biomass").astype(float)
R["coal_biomass_counts"] = {"records": c3.cook_cat.value_counts().to_dict(),
                            "persons_ever": c3.groupby("cook_cat")["ID12"].nunique().to_dict()}
print("counts", R["coal_biomass_counts"])
m, meta = fit_gee(c3, ["coal", "biomass"])
r = rec("CB_M0_coal", m, meta, "coal")
r = rec("CB_M0_biomass", m, meta, "biomass")
# joint wald coal = biomass, difference
idx = {n: i for i, n in enumerate(m.params.index)}
b = m.params.values; V = np.asarray(m.cov_params())
w = np.zeros((1, len(m.params))); w[0, idx["coal"]] = 1; w[0, idx["biomass"]] = -1
diff = float(w @ b); se_d = float(np.sqrt(w @ V @ w.T)); stat = float((w @ b) @ np.linalg.inv(w @ V @ w.T) @ (w @ b))
from scipy.stats import chi2
R["CB_M0_diff"] = {"diff_coal_minus_biomass": diff, "se": se_d, "ci_low": diff - 1.96 * se_d, "ci_high": diff + 1.96 * se_d,
                   "chi2": stat, "df": 1, "p": float(chi2.sf(stat, 1)), "has_const": meta["has_const"], "rank_full": meta["rank_full"]}
print("diff coal-biomass", round(diff, 4), "SE", round(se_d, 4), "p", round(R["CB_M0_diff"]["p"], 4))

# baseline 2011 exposure (from v4_full 2011 records)
v4f = pd.read_csv(f"{BASE}/charls_cesd_2011_2023_v4_full.csv", dtype={"ID12": str})
b11 = v4f[v4f["wave"] == 2011].drop_duplicates("ID12")[["ID12", "cook_code"]].copy()
b11["b_cook_cat"] = np.select([b11.cook_code == 1, b11.cook_code == 6, b11.cook_code.isin([2, 3, 4, 5])],
                              ["coal", "biomass", "clean"], default="other_or_missing")  # 2011 code 7=other→缺失
b11["b_coal"] = (b11["b_cook_cat"] == "coal").astype(float)
b11["b_biomass"] = (b11["b_cook_cat"] == "biomass").astype(float)
b11.loc[~b11["b_cook_cat"].isin(["clean", "coal", "biomass"]), ["b_coal", "b_biomass"]] = np.nan
d2 = d.merge(b11[["ID12", "b_cook_cat", "b_coal", "b_biomass"]], on="ID12", how="left")
bm = d2[d2["b_cook_cat"].isin(["clean", "coal", "biomass"])].copy()
m, meta = fit_gee(bm, ["b_coal", "b_biomass"])
rec("CB_baseline2011_coal", m, meta, "b_coal")
rec("CB_baseline2011_biomass", m, meta, "b_biomass")
_idx = {n: i for i, n in enumerate(m.params.index)}; _b = m.params.values; _V = np.asarray(m.cov_params())
_w = np.zeros((1, len(m.params))); _w[0, _idx["b_coal"]] = 1; _w[0, _idx["b_biomass"]] = -1
_d = float(_w @ _b); _se = float(np.sqrt(_w @ _V @ _w.T)); _st = _d ** 2 / _se ** 2
R["CB_baseline_diff"] = {"diff_coal_minus_biomass": _d, "se": _se, "ci_low": _d - 1.96 * _se, "ci_high": _d + 1.96 * _se,
                         "chi2": _st, "df": 1, "p": float(chi2.sf(_st, 1)), "has_const": meta["has_const"], "rank_full": meta["rank_full"]}
print("baseline diff coal-biomass", round(_d, 4), "SE", round(_se, 4), "p", round(R["CB_baseline_diff"]["p"], 4))
R["CB_baseline_counts"] = {"records": bm["b_cook_cat"].value_counts().to_dict(),
                           "persons": bm.groupby("b_cook_cat")["ID12"].nunique().to_dict()}
# M3 CCA
ok3 = d[["married_2011", "pce_q5", "smoking_3cat", "alcohol_3cat", "bmi_cat4", "comorb12_cat", "adl_iadl_any"]].notna().all(axis=1)
c3m3 = d[ok3 & d.cook_cat.isin(["clean", "coal", "biomass"])].copy()
c3m3["coal"] = (c3m3.cook_cat == "coal").astype(float); c3m3["biomass"] = (c3m3.cook_cat == "biomass").astype(float)
R["CB_M3_counts"] = {"records": c3m3.cook_cat.value_counts().to_dict(),
                     "persons": c3m3.groupby("cook_cat")["ID12"].nunique().to_dict()}
m, meta = fit_gee(c3m3, ["coal", "biomass"], covset="M3")
rec("CB_M3_coal", m, meta, "coal")
rec("CB_M3_biomass", m, meta, "biomass")
idx = {n: i for i, n in enumerate(m.params.index)}; b = m.params.values; V = np.asarray(m.cov_params())
w = np.zeros((1, len(m.params))); w[0, idx["coal"]] = 1; w[0, idx["biomass"]] = -1
diff = float(w @ b); se_d = float(np.sqrt(w @ V @ w.T)); stat = float(diff ** 2 / se_d ** 2)
R["CB_M3_diff"] = {"diff": diff, "se": se_d, "ci_low": diff - 1.96 * se_d, "ci_high": diff + 1.96 * se_d,
                   "chi2": stat, "p": float(chi2.sf(stat, 1)), "has_const": meta["has_const"], "rank_full": meta["rank_full"]}

# ---------------- 2) cook x heat (3 waves) ----------------
print("\n== 2) cook x heat ==")
w3 = d[d["wave"].isin([2011, 2013, 2020])].copy()
w3["cook_solid2"] = np.where(w3.cook_cat.isin(["clean", "coal", "biomass"]),
                              np.where(w3.cook_cat == "clean", 0.0, 1.0), np.nan)
w3["heat2"] = np.where(w3.heat_cat.isin(["clean", "solid"]), np.where(w3.heat_cat == "solid", 1.0, 0.0), np.nan)
R["heat3_exclusions"] = {"three_wave_records": int(len(w3)),
                         "heat_nonexplicit": int(w3.heat_cat.isin(["noheat", "other_or_missing"]).sum()),
                         "cook_nocook_or_missing": int(w3.cook_solid2.isna().sum()),
                         "unique_excluded": int(len(w3) - (w3.cook_solid2.notna() & w3.heat2.notna()).sum())}
hm = w3[w3["cook_solid2"].notna() & w3["heat2"].notna()].copy()
hm["cook_only"] = ((hm.cook_solid2 == 1) & (hm.heat2 == 0)).astype(float)
hm["heat_only"] = ((hm.cook_solid2 == 0) & (hm.heat2 == 1)).astype(float)
hm["both_solid"] = ((hm.cook_solid2 == 1) & (hm.heat2 == 1)).astype(float)
hm["both_clean"] = ((hm.cook_solid2 == 0) & (hm.heat2 == 0)).astype(float)
R["heat3_cells"] = {"records": hm[["both_clean", "cook_only", "heat_only", "both_solid"]].astype(int).apply(lambda s: int(s.sum())).to_dict(),
                    "persons": {c: int(hm.loc[hm[c] == 1, "ID12"].nunique()) for c in ["both_clean", "cook_only", "heat_only", "both_solid"]},
                    "by_wave": pd.crosstab(hm["wave"], np.select([hm.both_clean == 1, hm.cook_only == 1, hm.heat_only == 1], ["both_clean", "cook_only", "heat_only"], "both_solid")).to_dict()}
print("cells", R["heat3_cells"])
m, meta = fit_gee(hm, ["cook_only", "heat_only", "both_solid"])
rec("CH3_joint_cook_only", m, meta, "cook_only")
rec("CH3_joint_heat_only", m, meta, "heat_only")
rec("CH3_joint_both_solid", m, meta, "both_solid")
# sensitivity: double main effects + interaction (same sample)
hm["solid_x_heat"] = hm["cook_solid2"] * hm["heat2"]
m, meta = fit_gee(hm, ["cook_solid2", "heat2", "solid_x_heat"])
rec("CH3_double_cook", m, meta, "cook_solid2")
rec("CH3_double_heat", m, meta, "heat2")
R["CH3_double_interaction"] = {"est": float(m.params["solid_x_heat"]), "se": float(m.bse["solid_x_heat"]),
                               "p": float(m.pvalues["solid_x_heat"]), "n": meta["n"], "N": meta["N"],
                               "rank_full": meta["rank_full"], "has_const": meta["has_const"]}
print("CH3 interaction p", round(R["CH3_double_interaction"]["p"], 4))

# ---------------- 3) fuel transition ----------------
print("\n== 3) transition ==")
d["widx"] = d["wave"].map({2011: 0, 2013: 1, 2015: 2, 2018: 3, 2020: 4, 2021: 5})
d["prev_solid"] = d.groupby("ID12")["solid_cook"].shift(1)
d["prev_cesd"] = d.groupby("ID12")["cesd"].shift(1)
d["prev_wave"] = d.groupby("ID12")["wave"].shift(1)
d["prev_age"] = d.groupby("ID12")["age"].shift(1)
d["prev_cook_cat"] = d.groupby("ID12")["cook_cat"].shift(1)
d["prev_widx"] = d.groupby("ID12")["widx"].shift(1)
adj = (d.prev_widx.notna() & (d.widx - d.prev_widx == 1) & d.prev_solid.notna() & d.prev_cesd.notna()
       & d.cesd.notna() & d.solid_cook.notna() & d.prev_cook_cat.notna())
pairs = d[adj].copy()
_nc = (pairs.cook_cat == "nocook") | (pairs.prev_cook_cat == "nocook")
R["transition_exclusions"] = {"adjacent_pairs_all": int(len(pairs)), "nocook_pairs_excluded": int(_nc.sum()),
                               "nocook_pairs_current": int((pairs.cook_cat == "nocook").sum()),
                               "nocook_pairs_prev": int((pairs.prev_cook_cat == "nocook").sum())}
tr = pairs[~_nc].copy()
tr["cls"] = np.select([(tr.prev_solid == 1) & (tr.solid_cook == 1), (tr.prev_solid == 1) & (tr.solid_cook == 0),
                       (tr.prev_solid == 0) & (tr.solid_cook == 1)], ["1to1", "1to0", "0to1"], default="0to0")
tr["t_0to0"] = (tr.cls == "0to0").astype(float)
tr["t_1to0"] = (tr.cls == "1to0").astype(float)
tr["t_0to1"] = (tr.cls == "0to1").astype(float)
R["transition_counts"] = {"records": tr.cls.value_counts().to_dict(),
                          "persons": tr.groupby("cls")["ID12"].nunique().to_dict(),
                          "by_wave": pd.crosstab(tr.wave, tr.cls).to_dict()}
print("transition counts", R["transition_counts"]["records"])
X = pd.concat([tr[["t_0to0", "t_1to0", "t_0to1"]].astype(float),
               covar_matrix(tr, covset=None,
                            extra=None)], axis=1)
# replace age with prev age, and add prev_cesd
X = X.drop(columns=["age"])
X["age_prev"] = tr["prev_age"].astype(float)
X["cesd_prev"] = tr["prev_cesd"].astype(float)
# imonth should be current; wave FE already included (current); const 已在 covar_matrix 中
X = X.loc[:, [c for c in X.columns if X[c].nunique() > 1 or c == "const"]]
X = X.loc[:, ~X.columns.duplicated()]
assert np.isfinite(X.values).all()
m = sm.GEE(tr["cesd"].astype(float).values, X, groups=tr["ID12"].values, family=Gaussian(), cov_struct=Exchangeable()).fit()
meta = {"n": int(len(tr)), "N": int(tr.ID12.nunique()), "n_cols": int(X.shape[1]), "rank": int(np.linalg.matrix_rank(X.values)),
        "rank_full": bool(np.linalg.matrix_rank(X.values) == X.shape[1]), "has_const": True}
rec("TR_1to0_vs_1to1", m, meta, "t_1to0")
rec("TR_0to0_vs_1to1", m, meta, "t_0to0")
rec("TR_0to1_vs_1to1", m, meta, "t_0to1")
# contrast 0to1 - 0to0 (both start clean): EXP(b3 - b1) compared? spec: 0to1 vs 0to0 = β(0to1) − β(0to0)
idx = {n: i for i, n in enumerate(m.params.index)}; b = m.params.values; V = np.asarray(m.cov_params())
w = np.zeros((1, len(m.params))); w[0, idx["t_0to1"]] = 1; w[0, idx["t_0to0"]] = -1
est = float(w @ b); se = float(np.sqrt(w @ V @ w.T)); stat = est ** 2 / se ** 2
R["TR_contrast_0to1_minus_0to0"] = {"est": est, "se": se, "ci_low": est - 1.96 * se, "ci_high": est + 1.96 * se,
                                    "chi2": stat, "p": float(chi2.sf(stat, 1)), "n": meta["n"], "N": meta["N"],
                                    "has_const": True, "rank_full": meta["rank_full"]}
print("TR contrast 0to1-0to0", round(est, 4), "SE", round(se, 4), "p", round(R["TR_contrast_0to1_minus_0to0"]["p"], 4))
# sensitivity: 2011->2013 4-class OLS (city cluster)
t13 = tr[(tr.prev_wave == 2011) & (tr.wave == 2013)].copy()
Xo = pd.concat([t13[["t_0to0", "t_1to0", "t_0to1"]].astype(float),
                pd.concat([t13[["age", "female", "urban"]].astype(float), cat_dum(t13, "edu4", "edu4"),
                           cat_dum(t13, "city", "city"), cat_dum(t13, "imonth", "imonth")], axis=1)], axis=1)
Xo["age_prev"] = t13["prev_age"].astype(float); Xo["cesd_prev"] = t13["prev_cesd"].astype(float)
Xo = Xo.drop(columns=["age"])
Xo = sm.add_constant(Xo, has_constant="add")
Xo = Xo.loc[:, [c for c in Xo.columns if Xo[c].nunique() > 1 or c == "const"]]
o = sm.OLS(t13["cesd"].astype(float).values, Xo).fit(cov_type="cluster", cov_kwds={"groups": t13["city"].values})
for nm, var in [("TR2011_13_1to0", "t_1to0"), ("TR2011_13_0to0", "t_0to0"), ("TR2011_13_0to1", "t_0to1")]:
    R[nm] = {"est": float(o.params[var]), "se": float(o.bse[var]), "ci_low": float(o.conf_int().loc[var, 0]),
             "ci_high": float(o.conf_int().loc[var, 1]), "p": float(o.pvalues[var]), "n": int(len(t13)),
             "N": int(t13.ID12.nunique()), "has_const": True, "rank_full": bool(np.linalg.matrix_rank(Xo.values) == Xo.shape[1])}
    print(nm, round(R[nm]["est"], 4), "SE", round(R[nm]["se"], 4), "p", round(R[nm]["p"], 4))
# OLS contrast 0to1 - 0to0
w = np.zeros(len(o.params)); w[list(o.params.index).index("t_0to1")] = 1; w[list(o.params.index).index("t_0to0")] = -1
est = float(w @ o.params.values); se = float(np.sqrt(w @ o.cov_params() @ w))
R["TR2011_13_contrast_0to1_minus_0to0"] = {"est": est, "se": se, "ci_low": est - 1.96 * se, "ci_high": est + 1.96 * se,
                                             "n": int(len(t13)), "N": int(t13.ID12.nunique()),
                                             "has_const": True, "rank_full": bool(np.linalg.matrix_rank(Xo.values) == Xo.shape[1])}
R["transition_counts"]["2011to2013"] = {"records": t13.cls.value_counts().to_dict(),
                                         "persons": t13.ID12.nunique()}

# ---------------- 4) no-cook sensitivity ----------------
print("\n== 4) no-cook sensitivity ==")
nc = d[d.cook_cat != "nocook"].copy()
X = pd.concat([nc[["solid_cook"]].astype(float), covar_matrix(nc)], axis=1)
X = X.loc[:, [c for c in X.columns if X[c].nunique() > 1 or c == "const"]]
m = sm.GEE(nc["cesd"].astype(float).values, X, groups=nc["ID12"].values, family=Gaussian(), cov_struct=Exchangeable()).fit()
meta = {"n": int(len(nc)), "N": int(nc.ID12.nunique()), "n_cols": int(X.shape[1]),
        "rank_full": bool(np.linalg.matrix_rank(X.values) == X.shape[1]), "has_const": True}
r = rec("NC_excl_nocook_M0", m, meta, "solid_cook")
R["NC_excl_nocook_M0"]["pct_change_vs_03841"] = float((r["est"] - 0.3841) / 0.3841 * 100)
R["NC_excl_nocook_M0"]["nocook_share_by_wave"] = {int(k): float(v) for k, v in d.groupby("wave")["cook_cat"].apply(lambda s: (s == "nocook").mean()).items()}
print("excl no-cook pct change", round(R["NC_excl_nocook_M0"]["pct_change_vs_03841"], 2), "%")

R["meta"] = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "elapsed_s": round(time.time() - t0, 1),
             "software": "statsmodels 0.14.6 GEE exchangeable Gaussian identity; cluster ID12; intercept + drop_first dummies"}
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(R, f, ensure_ascii=False, indent=1, default=str)
print("saved", OUT, "elapsed", round(time.time() - t0, 1))
