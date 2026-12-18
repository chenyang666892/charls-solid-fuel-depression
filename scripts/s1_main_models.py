# -*- coding: utf-8 -*-
"""
S1 主模型重跑（2026-12-17）
按 Gemini-4-Neon 指导 (R03) + GPT-6-Sol 监督 (R04)：
  - 所有 GEE/logit 设计矩阵统一「截距 + drop_first 哑变量」；设计矩阵核验 const/满秩
  - 主估计锁定全样本 M0 GEE exchangeable β（有截距）= 0.384（0.275–0.493）
  - 递进模型 M1–M3（完整病例，列报「调整分析」）；M0 在同一 M3 CCA 样本对照
  - MICE（Python 链式方程 s1_mice.py，m=20，maxit=10，仅基线预测因子）→ M3-MICE（69,592 条）Rubin 合并
  - within-between / 个体 FE + Mundlak
  - 亚组交互（sex、基线年龄<60/≥60、urban、north/south、wave） + BH-FDR + 分层估计
  - 敏感性：剔 2020–2023；iyear FE；二分类 GEE logit（exchangeable/independence）+ modified Poisson PR；
    协变量单项替换（iadl_no_cook_any / cardiometab6_cat / asset_q5）
输出：s1_results.json（位于 CHARLS_BASE）
"""
import os
import json, time, warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.genmod.cov_struct import Exchangeable, Independence
from statsmodels.genmod.families import Gaussian, Binomial, Poisson
from scipy.stats import chi2, t as tdist

warnings.filterwarnings("ignore")
BASE = os.environ.get("CHARLS_BASE", ".")
OUT = f"{BASE}/s1_results.json"
R = {}          # results
t0 = time.time()

# ---------------- 0) data ----------------
d = pd.read_csv(f"{BASE}/charls_cesd_2011_2023_v4_solid.csv", dtype={"ID12": str})
ce = pd.read_csv(f"{BASE}/v4_cov_extra.csv", dtype={"ID12": str})
d = d.merge(ce, on="ID12", how="left", validate="many_to_one")
d["female"] = (pd.to_numeric(d["sex"], errors="coerce") == 2).astype(float)
d["age2011"] = 2011 - pd.to_numeric(d["birthyear"], errors="coerce")
d["age60"] = (d["age2011"] >= 60).astype(float)
north_kw = ["北京", "天津", "河北", "山西", "内蒙古", "辽宁", "吉林", "黑龙江", "山东", "河南", "陕西", "甘肃", "青海", "宁夏", "新疆"]
d["north"] = d["province"].astype(str).apply(lambda s: int(any(k in s for k in north_kw)))
d["wy"] = np.where(d["wave"] == 2021, d["iyear"], d["wave"]).astype(int)   # 波次 FE + 第六轮访谈年份 2021/2022/2023
print("north records", d.groupby("north").size().to_dict(), "persons", d.groupby("north")["ID12"].nunique().to_dict())

ok1 = d[["married_2011", "pce_q5"]].notna().all(axis=1)
ok2 = ok1 & d[["smoking_3cat", "alcohol_3cat", "bmi_cat4"]].notna().all(axis=1)
ok3 = ok2 & d[["comorb12_cat", "adl_iadl_any"]].notna().all(axis=1)
R["samples"] = {
    "M0": [int(len(d)), int(d.ID12.nunique())],
    "M1": [int(ok1.sum()), int(d.loc[ok1, "ID12"].nunique())],
    "M2": [int(ok2.sum()), int(d.loc[ok2, "ID12"].nunique())],
    "M3": [int(ok3.sum()), int(d.loc[ok3, "ID12"].nunique())],
}
print("samples", R["samples"])


# ---------------- helpers ----------------
def cat_dum(df, col, prefix, ref=None):
    s = df[col]
    vals = sorted(pd.Series(s.dropna().unique()).tolist())
    cats = [v for v in vals if v != ref] if ref is not None else vals[1:]
    return pd.DataFrame({f"{prefix}_{v}": (s == v).astype(float) for v in cats}, index=df.index)


def build_X(df, covset=None, fe=("edu4", "wave", "imonth", "city"), iyear_fe=False):
    parts = [df[["solid_cook", "age", "female", "urban"]].astype(float)]
    for c in ["edu4"]:
        parts.append(cat_dum(df, c, c))
    if not iyear_fe:
        parts.append(cat_dum(df, "wave", "wave"))
    else:
        parts.append(cat_dum(df, "wy", "wy"))
    parts.append(cat_dum(df, "imonth", "imonth"))
    parts.append(cat_dum(df, "city", "city"))
    if covset is not None:
        parts.append(df[["married_2011"]].astype(float))
        if covset == "M1_pce_lin":
            parts.append(pd.DataFrame({"pce_lin": pd.to_numeric(df["pce_q5"], errors="coerce")}, index=df.index))
        elif covset in ("M1_asset", "M3_asset"):
            parts.append(cat_dum(df, "asset_q5", "asset", ref=1))
        else:
            parts.append(cat_dum(df, "pce_q5", "pce", ref=1))
        if covset in ("M2", "M3", "M3_nocook", "M3_cardio", "M3_asset"):
            parts.append(cat_dum(df, "smoking_3cat", "smoke", ref=0))
            parts.append(cat_dum(df, "alcohol_3cat", "alcohol", ref=0))
            parts.append(cat_dum(df, "bmi_cat4", "bmi", ref=2))
        if covset == "M3":
            parts.append(cat_dum(df, "comorb12_cat", "comorb", ref=0))
            parts.append(df[["adl_iadl_any"]].astype(float))
        if covset == "M3_nocook":
            parts.append(cat_dum(df, "comorb12_cat", "comorb", ref=0))
            parts.append(df[["iadl_no_cook_any"]].astype(float))
        if covset == "M3_cardio":
            parts.append(cat_dum(df, "cardiometab6_cat", "cardio", ref=0))
            parts.append(df[["adl_iadl_any"]].astype(float))
        if covset == "M3_asset":
            parts.append(cat_dum(df, "comorb12_cat", "comorb", ref=0))
            parts.append(df[["adl_iadl_any"]].astype(float))
    X = pd.concat(parts, axis=1)
    if X.isna().any().any():
        raise ValueError("NaN in design: " + ",".join(X.columns[X.isna().any()].tolist()[:5]))
    return X


def drop_const_zero(X):
    keep = [c for c in X.columns if X[c].nunique() > 1]
    return X[keep]


def fit_gee(df, covset=None, yvar="cesd", family="gaussian", cov="exchangeable",
            fe=("edu4", "wave", "imonth", "city"), iyear_fe=False, extra_X=None):
    X = build_X(df, covset=covset, fe=fe, iyear_fe=iyear_fe)
    if extra_X is not None:
        X = pd.concat([X, extra_X], axis=1)
    X = drop_const_zero(X)
    X = sm.add_constant(X, has_constant="add")
    # drop columns that became constant after adding const? no
    X = X.loc[:, ~X.columns.duplicated()]
    y = df[yvar].astype(float).values
    assert np.isfinite(X.values).all() and np.isfinite(y).all(), "non-finite in design"
    rank = int(np.linalg.matrix_rank(X.values))
    full = bool(rank == X.shape[1])
    from statsmodels.genmod import families as _fam
    fam = {"gaussian": _fam.Gaussian(), "binomial": _fam.Binomial(),
           "poisson": _fam.Poisson(), "cloglog": _fam.Binomial(link=_fam.links.CLogLog())}[family]
    cs = Exchangeable() if cov == "exchangeable" else Independence()
    m = sm.GEE(y, X, groups=df["ID12"].values, family=fam, cov_struct=cs).fit()
    return m, X, {"n": int(len(df)), "N": int(df["ID12"].nunique()), "n_cols": int(X.shape[1]),
                  "rank": rank, "rank_full": full, "has_const": bool("const" in X.columns)}


def rec(name, m, meta, var="solid_cook", exponentiate=False, note=""):
    b = float(m.params[var]); se = float(m.bse[var])
    lo, hi = [float(x) for x in m.conf_int().loc[var].tolist()]
    p = float(m.pvalues[var])
    r = {"est": b, "se": se, "ci_low": lo, "ci_high": hi, "p": p,
         "exp_est": float(np.exp(b)) if exponentiate else None,
         "exp_ci_low": float(np.exp(lo)) if exponentiate else None,
         "exp_ci_high": float(np.exp(hi)) if exponentiate else None,
         "n": meta["n"], "N": meta["N"], "n_cols": meta["n_cols"], "rank_full": meta["rank_full"],
         "has_const": meta["has_const"], "note": note}
    R[name] = r
    lab = f"{r['exp_est']:.3f} ({r['exp_ci_low']:.3f}-{r['exp_ci_high']:.3f})" if exponentiate else f"{b:.4f} ({lo:.4f}-{hi:.4f})"
    print(f"{name:28s} {lab} SE={se:.4f} p={p:.3g} n={meta['n']} N={meta['N']} rank_full={meta['rank_full']}")


def wald_joint(m, names):
    idx = {n: i for i, n in enumerate(m.params.index)}
    Rm = np.zeros((len(names), len(m.params)))
    for i, n in enumerate(names):
        Rm[i, idx[n]] = 1.0
    b = m.params.values
    V = np.asarray(m.cov_params())
    stat = float(b @ Rm.T @ np.linalg.inv(Rm @ V @ Rm.T) @ Rm @ b)
    df = len(names)
    return stat, df, float(chi2.sf(stat, df))


# ---------------- 1) main GEE (with intercept) ----------------
print("\n== main M0 ==")
m0, X0, mt0 = fit_gee(d)
rec("M0_full_GEE", m0, mt0)
R["M0_full_GEE"]["alpha"] = None if not hasattr(m0.cov_struct, "alpha") else float(getattr(m0.cov_struct, "alpha", np.nan))
# also independence + OLS for the record
m0i, X0i, mt0i = fit_gee(d, cov="independence")
rec("M0_full_GEE_independence", m0i, mt0i)
X0c_ols = sm.add_constant(drop_const_zero(build_X(d)))
o = sm.OLS(d["cesd"].astype(float).values, X0c_ols).fit(cov_type="cluster", cov_kwds={"groups": d["city"].values})
R["M0_full_OLS_citycl"] = {"est": float(o.params["solid_cook"]), "se": float(o.bse["solid_cook"]),
                            "ci_low": float(o.conf_int().loc["solid_cook", 0]), "ci_high": float(o.conf_int().loc["solid_cook", 1]),
                            "p": float(o.pvalues["solid_cook"]), "n": int(len(d)), "N": int(d.ID12.nunique()),
                            "has_const": True, "rank_full": bool(np.linalg.matrix_rank(X0c_ols.values) == X0c_ols.shape[1])}
lg = sm.GLM(d["cesd_ge10"].astype(float).values, X0c_ols, family=Binomial()).fit(cov_type="cluster", cov_kwds={"groups": d["city"].values})
R["M0_full_logit_citycl"] = {"est": float(lg.params["solid_cook"]), "se": float(lg.bse["solid_cook"]),
                              "exp_est": float(np.exp(lg.params["solid_cook"])),
                              "exp_ci_low": float(np.exp(lg.conf_int().loc["solid_cook", 0])),
                              "exp_ci_high": float(np.exp(lg.conf_int().loc["solid_cook", 1])),
                              "p": float(lg.pvalues["solid_cook"]), "n": int(len(d)), "N": int(d.ID12.nunique()),
                              "has_const": True, "rank_full": bool(np.linalg.matrix_rank(X0c_ols.values) == X0c_ols.shape[1])}
print("OLS", round(R["M0_full_OLS_citycl"]["est"], 4), "logit OR", round(R["M0_full_logit_citycl"]["exp_est"], 4))

# ---------------- 2) progressive models (CCA) ----------------
print("\n== M0 on M3 sample, M1-M3 ==")
m0c, _, mt0c = fit_gee(d[ok3])
rec("M0_on_M3sample", m0c, mt0c)
for nm, ok, cs in [("M1", ok1, "M1"), ("M2", ok2, "M2"), ("M3", ok3, "M3")]:
    mm, _, mt = fit_gee(d[ok], covset=cs)
    rec(nm, mm, mt)
# pce linear p-trend (M1)
mm, _, mt = fit_gee(d[ok1], covset="M1_pce_lin")
R["M1_pce_lin"] = {"pce_lin_coef": float(mm.params["pce_lin"]), "pce_lin_p": float(mm.pvalues["pce_lin"]),
                   "n": mt["n"], "N": mt["N"], "rank_full": mt["rank_full"], "note": "pce_q5 1-5 线性项 p-trend"}

# ---------------- 3) MICE (m=20) ----------------
print("\n== MICE ==")
try:
    imp = pd.read_csv(f"{BASE}/s1_mice_imputed.csv", dtype={"ID12": str})
    cuts = np.quantile(ce["pce_annual"].dropna().values, [0.2, 0.4, 0.6, 0.8]).tolist()
    R["mice_cuts"] = cuts
    qs = []
    for k in sorted(imp["imputation"].unique()):
        ii = imp[imp["imputation"] == k].set_index("ID12")
        d2 = d.drop(columns=["smoking_3cat", "alcohol_3cat", "bmi_cont", "bmi_cat4", "comorb12_cat", "adl_iadl_any", "pce_log", "pce_q5"]).copy()
        d2 = d2.join(ii.drop(columns=["imputation"]), on="ID12")
        d2["bmi_cat4"] = pd.cut(d2["bmi_cont"], [0, 18.5, 24, 28, np.inf], labels=[1, 2, 3, 4], right=False).astype(float)
        pce_imp = np.exp(d2["pce_log"].astype(float)) - 1
        d2["pce_q5"] = pd.cut(pce_imp, [-np.inf, *cuts, np.inf], labels=[1, 2, 3, 4, 5], right=True).astype(float)
        mm, _, mt = fit_gee(d2, covset="M3")
        if k == 1:
            mice_rank = mt["rank_full"]; mice_const = mt["has_const"]
        qs.append((float(mm.params["solid_cook"]), float(mm.bse["solid_cook"])))
        if k == 1:
            cmp = d[["ID12", "pce_q5"]].merge(d2[["ID12", "pce_q5"]], on="ID12", suffixes=("_obs", "_imp"))
            c2 = cmp[cmp["pce_q5_obs"].notna()]
            R["mice_imputation_check"] = {"pce_q5_exact_agreement_observed": float((c2["pce_q5_imp"] == c2["pce_q5_obs"]).mean())}
    Q = np.array([x[0] for x in qs]); U = np.array([x[1] for x in qs]) ** 2
    M = len(Q); Qbar = float(Q.mean()); Ubar = float(U.mean())
    B = float(((Q - Qbar) ** 2).sum() / (M - 1)); T = Ubar + (1 + 1 / M) * B
    lam = (1 + 1 / M) * B / T
    df_old = (M - 1) / lam ** 2 if lam > 0 else np.inf
    nu = (M - 1) * (1 + Ubar / ((1 + 1 / M) * B)) ** 2 if B > 0 else np.inf
    se = float(np.sqrt(T)); crit = float(tdist.ppf(0.975, nu)) if np.isfinite(nu) and nu > 0 else 1.96
    R["M3_MICE"] = {"est": Qbar, "se": se, "ci_low": Qbar - crit * se, "ci_high": Qbar + crit * se,
                    "p": float(2 * tdist.sf(abs(Qbar / se), nu)) if np.isfinite(nu) and nu > 0 else float(2 * (1 - tdist.cdf(abs(Qbar / se), 1e9))),
                    "m": int(M), "fmi": float(lam), "nu": float(nu), "n": int(len(d)), "N": int(d.ID12.nunique()),
                    "has_const": bool(mice_const), "rank_full": bool(mice_rank),
                    "per_imputation_est": [round(x, 4) for x in Q]}
    print("M3_MICE", round(Qbar, 4), "SE", round(se, 4), "CI", round(R["M3_MICE"]["ci_low"], 4), round(R["M3_MICE"]["ci_high"], 4), "FMI", round(lam, 3))
except Exception as e:
    R["M3_MICE"] = {"error": repr(e)}
    print("MICE error:", e)

# ---------------- 4) within-between / individual FE / Mundlak ----------------
print("\n== FE / Mundlak ==")
g = d.groupby("ID12")
d["solid_mean"] = g["solid_cook"].transform("mean")
d["solid_dev"] = d["solid_cook"] - d["solid_mean"]
d["age_mean"] = g["age"].transform("mean")
d["age_dev"] = d["age"] - d["age_mean"]


def fe_within(df, extra_time=None):
    sub = df.copy()
    D = pd.concat([cat_dum(sub, "wave", "wave"), cat_dum(sub, "imonth", "imonth")], axis=1)
    S = pd.concat([sub[["cesd", "solid_cook", "age"]].astype(float), D], axis=1)
    if extra_time is not None:
        S = pd.concat([S, extra_time], axis=1)
    Sd = S - S.groupby(sub["ID12"].values).transform("mean")
    for c in list(Sd.columns):
        if c != "cesd" and Sd[c].nunique() <= 1:
            Sd = Sd.drop(columns=[c])
    yv = Sd["cesd"].values; Xd = Sd.drop(columns=["cesd"])
    fit = sm.OLS(yv, Xd).fit(cov_type="cluster", cov_kwds={"groups": sub["ID12"].values})
    within_var_persons = int(sub.groupby("ID12")["solid_cook"].nunique().gt(1).sum())
    return fit, {"n": int(len(sub)), "N": int(sub["ID12"].nunique()), "n_persons_within_var": within_var_persons,
                 "has_const": False, "rank_full": bool(np.linalg.matrix_rank(Xd.values) == Xd.shape[1]),
                 "n_cols": int(Xd.shape[1])}


fit_fe, mt_fe = fe_within(d)
b = float(fit_fe.params["solid_cook"]); se = float(fit_fe.bse["solid_cook"])
R["individual_FE"] = {"est": b, "se": se, "ci_low": float(b - 1.96 * se), "ci_high": float(b + 1.96 * se),
                      "p": float(fit_fe.pvalues["solid_cook"]), "n": mt_fe["n"], "N": mt_fe["N"],
                      "n_persons_within_var": mt_fe["n_persons_within_var"], "has_const": False,
                      "rank_full": mt_fe["rank_full"], "note": "within-transformed OLS, cluster(ID) robust SE; intercept absorbed"}
print("individual_FE", round(b, 4), "SE", round(se, 4), "p", float(fit_fe.pvalues["solid_cook"]), "persons within variation", mt_fe["n_persons_within_var"])

fit_fe3, mt_fe3 = fe_within(d[ok3])
b = float(fit_fe3.params["solid_cook"]); se = float(fit_fe3.bse["solid_cook"])
R["individual_FE_M3sample"] = {"est": b, "se": se, "ci_low": float(b - 1.96 * se), "ci_high": float(b + 1.96 * se),
                               "p": float(fit_fe3.pvalues["solid_cook"]), "n": mt_fe3["n"], "N": mt_fe3["N"],
                               "has_const": False, "rank_full": mt_fe3["rank_full"]}
print("individual_FE_M3sample", round(b, 4), "SE", round(se, 4), "p", float(fit_fe3.pvalues["solid_cook"]))

# Mundlak: GEE exchangeable with solid_dev, solid_mean, age_dev, age_mean instead of solid_cook/age
Xm = build_X(d)
Xm = Xm.drop(columns=["solid_cook", "age"])
Xm["solid_dev"] = d["solid_dev"].astype(float)
Xm["solid_mean"] = d["solid_mean"].astype(float)
Xm["age_dev"] = d["age_dev"].astype(float)
Xm["age_mean"] = d["age_mean"].astype(float)
Xm = sm.add_constant(Xm)
mm = sm.GEE(d["cesd"].astype(float).values, Xm, groups=d["ID12"].values, family=Gaussian(),
            cov_struct=Exchangeable()).fit()
for nm_var, lab in [("solid_dev", "within"), ("solid_mean", "between")]:
    R[f"Mundlak_{lab}"] = {"est": float(mm.params[nm_var]), "se": float(mm.bse[nm_var]),
                           "ci_low": float(mm.conf_int().loc[nm_var, 0]), "ci_high": float(mm.conf_int().loc[nm_var, 1]),
                           "p": float(mm.pvalues[nm_var]), "n": int(len(d)), "N": int(d.ID12.nunique()),
                           "has_const": True, "rank_full": bool(np.linalg.matrix_rank(Xm.values) == Xm.shape[1])}
    print("Mundlak", lab, round(R[f"Mundlak_{lab}"]["est"], 4), "SE", round(R[f"Mundlak_{lab}"]["se"], 4), "p", R[f"Mundlak_{lab}"]["p"])

# Mundlak on M3 CCA sample (sensitivity)
Xm3 = build_X(d[ok3])
Xm3 = Xm3.drop(columns=["solid_cook", "age"])
Xm3["solid_dev"] = d.loc[ok3, "solid_dev"].astype(float)
Xm3["solid_mean"] = d.loc[ok3, "solid_mean"].astype(float)
Xm3["age_dev"] = d.loc[ok3, "age_dev"].astype(float)
Xm3["age_mean"] = d.loc[ok3, "age_mean"].astype(float)
Xm3 = sm.add_constant(Xm3)
mm3 = sm.GEE(d.loc[ok3, "cesd"].astype(float).values, Xm3, groups=d.loc[ok3, "ID12"].values, family=Gaussian(),
             cov_struct=Exchangeable()).fit()
for nm_var, lab in [("solid_dev", "within"), ("solid_mean", "between")]:
    R[f"Mundlak_{lab}_M3sample"] = {"est": float(mm3.params[nm_var]), "se": float(mm3.bse[nm_var]),
                                    "ci_low": float(mm3.conf_int().loc[nm_var, 0]), "ci_high": float(mm3.conf_int().loc[nm_var, 1]),
                                    "p": float(mm3.pvalues[nm_var]), "n": int(ok3.sum()), "N": int(d.loc[ok3, "ID12"].nunique()),
                                    "has_const": True, "rank_full": bool(np.linalg.matrix_rank(Xm3.values) == Xm3.shape[1])}
    print("Mundlak M3sample", lab, round(R[f"Mundlak_{lab}_M3sample"]["est"], 4), "SE", round(R[f"Mundlak_{lab}_M3sample"]["se"], 4))

# ---------------- 5) subgroup interactions ----------------
print("\n== subgroups ==")
subsets = [("sex", "female"), ("age60", "age60"), ("urban", "urban"), ("north", "north")]
pvals = []
for lab, var in subsets:
    X = build_X(d)
    if var not in ("female", "urban", "north"):   # north 由 city FE 吸收，只加交互项
        X = pd.concat([X, pd.DataFrame({var: d[var].astype(float)}, index=d.index)], axis=1)
    X[f"solid_x_{var}"] = d["solid_cook"].astype(float) * d[var].astype(float)
    X = sm.add_constant(X)
    mm = sm.GEE(d["cesd"].astype(float).values, X, groups=d["ID12"].values, family=Gaussian(),
                cov_struct=Exchangeable()).fit()
    p = float(mm.pvalues[f"solid_x_{var}"])
    R[f"interaction_{lab}"] = {"interaction_p": p, "interaction_b": float(mm.params[f"solid_x_{var}"]),
                               "interaction_se": float(mm.bse[f"solid_x_{var}"]),
                               "n": int(len(d)), "N": int(d.ID12.nunique()), "has_const": bool("const" in X.columns),
                               "rank_full": bool(np.linalg.matrix_rank(X.values) == X.shape[1])}
    pvals.append((lab, p))
    print("interaction", lab, "p", round(p, 4))
# wave interaction joint
Xw = build_X(d)
names_w = []
for w in [2013, 2015, 2018, 2020, 2021]:
    nm = f"solid_x_wave_{w}"
    Xw[nm] = d["solid_cook"].astype(float) * (d["wave"] == w).astype(float)
    names_w.append(nm)
Xw = sm.add_constant(Xw)
mw = sm.GEE(d["cesd"].astype(float).values, Xw, groups=d["ID12"].values, family=Gaussian(),
            cov_struct=Exchangeable()).fit()
stat, dfw, pw = wald_joint(mw, names_w)
R["interaction_wave"] = {"chi2": stat, "df": dfw, "p": pw, "n": int(len(d)), "N": int(d.ID12.nunique()),
                         "has_const": bool("const" in Xw.columns), "rank_full": bool(np.linalg.matrix_rank(Xw.values) == Xw.shape[1])}
pvals.append(("wave", pw))
print("interaction wave p", round(pw, 4))

# BH-FDR across 5 tests
pairs = sorted(pvals, key=lambda x: x[1])
qs = {}
mtest = len(pairs)
for i, (lab, p) in enumerate(pairs):
    q = min(1.0, p * mtest / (i + 1))
    qs[lab] = q
# enforce monotonic; redo properly
vals = [p for _, p in pairs]
qq = [min(1.0, v * mtest / (i + 1)) for i, v in enumerate(vals)]
for i in range(mtest - 2, -1, -1):
    qq[i] = min(qq[i], qq[i + 1])
R["interaction_FDR"] = {pairs[i][0]: {"p": vals[i], "q": float(qq[i])} for i in range(mtest)}

# stratum-specific estimates (M0 design within stratum)
for lab, var in subsets + [("wave", "wave")]:
    vals_u = sorted(d[var].dropna().unique())
    for v in vals_u:
        sub = d[d[var] == v]
        try:
            mm, _, mt = fit_gee(sub)
            R[f"strat_{lab}_{v}"] = {"est": float(mm.params["solid_cook"]), "se": float(mm.bse["solid_cook"]),
                                     "ci_low": float(mm.conf_int().loc["solid_cook", 0]), "ci_high": float(mm.conf_int().loc["solid_cook", 1]),
                                     "p": float(mm.pvalues["solid_cook"]), "n": mt["n"], "N": mt["N"],
                                     "has_const": mt["has_const"], "rank_full": mt["rank_full"]}
            print(f"strat {lab}={v}: {mm.params['solid_cook']:.3f} ({mm.bse['solid_cook']:.3f}) n={mt['n']} N={mt['N']}")
        except Exception as e:
            R[f"strat_{lab}_{v}"] = {"error": repr(e)}
# baseline age group counts
R["age60_counts"] = {"records": d.groupby("age60").size().to_dict(), "persons": d.groupby("age60")["ID12"].nunique().to_dict()}

# ---------------- 6) sensitivity ----------------
print("\n== sensitivity ==")
# (a) exclude 2020-2023
de = d[d["wave"].isin([2011, 2013, 2015, 2018])]
mm, _, mt = fit_gee(de)
rec("S_excl2020_M0", mm, mt)
ok3e = ok3[de.index]
mm, _, mt = fit_gee(de[ok3e])
rec("S_excl2020_M3", mm, mt)
# (b) interview-year FE
mm, _, mt = fit_gee(d, iyear_fe=True)
rec("S_iyearFE_M0", mm, mt)
# (c) binary outcomes: GEE logit exchangeable/independence + modified Poisson
for covnm, covs in [("exch", "exchangeable"), ("indep", "independence")]:
    mm, _, mt = fit_gee(d, yvar="cesd_ge10", family="binomial", cov=covs)
    rec(f"S_logitGEE_{covnm}", mm, mt, exponentiate=True)
mm, _, mt = fit_gee(d, yvar="cesd_ge10", family="poisson", cov="exchangeable")
rec("S_poissonGEE_PR_exch", mm, mt, exponentiate=True)
mm, _, mt = fit_gee(d, yvar="cesd_ge10", family="poisson", cov="independence")
rec("S_poissonGEE_PR_indep", mm, mt, exponentiate=True)
# d) replacement models
mask_nc = ok2 & d[["comorb12_cat", "iadl_no_cook_any"]].notna().all(axis=1)
mm, _, mt = fit_gee(d[mask_nc], covset="M3_nocook"); rec("S_M3_nocook_IADL", mm, mt)
mask_cd = ok2 & d[["cardiometab6_cat", "adl_iadl_any"]].notna().all(axis=1)
mm, _, mt = fit_gee(d[mask_cd], covset="M3_cardio"); rec("S_M3_cardiometab", mm, mt)
mask_as = d[["married_2011", "asset_q5", "smoking_3cat", "alcohol_3cat", "bmi_cat4", "comorb12_cat", "adl_iadl_any"]].notna().all(axis=1)
mm, _, mt = fit_gee(d[mask_as], covset="M3_asset"); rec("S_M3_asset", mm, mt)

# ---------------- save ----------------
R["meta"] = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "elapsed_s": round(time.time() - t0, 1),
             "outcome": "cesd (0-30); binary cesd_ge10", "fe": "edu4+wave+imonth+city dummies (drop_first) + const",
             "software": "statsmodels 0.14.6; Python chained-equations MICE (BayesianRidge + logistic/multinomial, m=20, maxit=10, seed 20261217+k)"}
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(R, f, ensure_ascii=False, indent=1, default=str)
print("saved", OUT, "elapsed", round(time.time() - t0, 1))
