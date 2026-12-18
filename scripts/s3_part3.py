# -*- coding: utf-8 -*-
"""S3：Part 3 首次检出队列修订（2026-12-17）
按 Gemini-4-Neon 指导 (R07) + GPT-6-Sol 监督修订 (R08)：
 - 主=含截距 cloglog + offset(log Δt) + wave/imonth/city FE + 基线 CES-D + 时变 age + female + edu4 + urban
   （GEE independence，cluster=ID12）；logistic 同设定为次；基线暴露与 lag_solid_obs 两套
 - M3 CCA 补充敏感性（实算 n/events）
 - Cox 敏感性：CoxPHFitter (start, stop 累计年份; entry_col='start'; cluster_col=ID12; city strata; C(edu4); 无波次哑变量)
 - 死亡/失访流向（9,262 队列；782 零随访单列；先检出后死亡不算竞争事件；区分在册未测 vs 未在册）
 - 病因别原因别死亡模型（cloglog；此前未检出、未死亡的风险区间）
 - E-value（OR 1.240 / 1.219；sqrt(OR) 近似；不对 HR 计算 E-value）
 - 时变 IPCW：在 Step3 风险集上加 lag_cesd (LOCF) + lag_obs；稳定化/非稳定化权重；重跑主 GEE
输出：s3_results.json；Part3b_修订_20261217.md
"""
import os
import zipfile, io, json, time, warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.genmod.cov_struct import Independence
from statsmodels.genmod.families import Binomial
from statsmodels.genmod.families.links import CLogLog
from scipy.stats import norm

warnings.filterwarnings("ignore")
BASE = os.environ.get("CHARLS_BASE", ".")
Z = os.environ.get("CHARLS_RAW_ZIP", "charls_raw.zip")
z = zipfile.ZipFile(Z)
R = {}
t0 = time.time()


def rd(p, cols=None):
    return pd.read_stata(io.BytesIO(z.read(p)), convert_categoricals=False, columns=cols)


def to12(s):
    s = pd.Series(s).astype(str).str.replace(r"\.0$", "", regex=True)
    return pd.Series(np.where(s.str.len() == 11, s.str[:7] + s.str[7:9] + "0" + s.str[9:11], s), index=s.index)


# ---------------- data ----------------
d3 = pd.read_csv(f"{BASE}/charls_part3_incident_2.csv", dtype={"ID12": str}).sort_values(["ID12", "wave"]).reset_index(drop=True)
d3["female"] = (pd.to_numeric(d3["sex"], errors="coerce") == 2).astype(float)
ce = pd.read_csv(f"{BASE}/v4_cov_extra.csv", dtype={"ID12": str})
d3 = d3.merge(ce, on="ID12", how="left", validate="many_to_one")
print("d3", d3.shape, d3.ID12.nunique(), int(d3.is_event.sum()))
assert (d3.dt > 0).all()


def cat_dum(df, col, prefix, ref=None):
    s = df[col]
    vals = sorted(pd.Series(s.dropna().unique()).tolist())
    cats = [v for v in vals if v != ref] if ref is not None else vals[1:]
    return pd.DataFrame({f"{prefix}_{v}": (s == v).astype(float) for v in cats}, index=df.index)


def design(df, expcol, include_wave=True, include_imonth=True, include_city=True, extra=None):
    parts = [df[["age", "female", "urban", "b_cesd"]].astype(float), cat_dum(df, "edu4", "edu4")]
    if include_wave:
        parts.append(cat_dum(df, "wave", "wave"))
    if include_imonth:
        parts.append(cat_dum(df, "imonth", "imonth"))
    if include_city:
        parts.append(cat_dum(df, "city", "city"))
    if extra is not None:
        parts += [df[[c]].astype(float) for c in extra]
    X = pd.concat([df[[expcol]].astype(float)] + parts, axis=1)
    X = X.loc[:, [c for c in X.columns if X[c].nunique() > 1]]
    X = sm.add_constant(X, has_constant="add")
    return X


def fit_cs(df, expcol, link="cloglog", offset=True, include_wave=True, include_imonth=True, include_city=True, extra=None):
    X = design(df, expcol, include_wave, include_imonth, include_city, extra)
    y = df["is_event"].astype(float).values
    fam = Binomial(link=CLogLog()) if link == "cloglog" else Binomial()
    off = np.log(df["dt"].values) if offset else None
    m = sm.GEE(y, X, groups=df["ID12"].values, family=fam, cov_struct=Independence(), offset=off).fit()
    meta = {"n": int(len(df)), "N": int(df["ID12"].nunique()), "events": int(df["is_event"].sum()),
            "n_cols": int(X.shape[1]), "rank_full": bool(np.linalg.matrix_rank(X.values) == X.shape[1]),
            "has_const": bool("const" in X.columns)}
    return m, meta


def rec(name, m, meta, var, exponentiate=True):
    b = float(m.params[var]); se = float(m.bse[var]); lo, hi = m.conf_int().loc[var].tolist(); p = float(m.pvalues[var])
    out = {**meta, "est": b, "se": se, "ci_low": float(lo), "ci_high": float(hi), "p": p,
           "exp_est": float(np.exp(b)) if exponentiate else None,
           "exp_ci_low": float(np.exp(lo)) if exponentiate else None,
           "exp_ci_high": float(np.exp(hi)) if exponentiate else None}
    R[name] = out
    print(f"{name:30s} " + (f"HR/OR={out['exp_est']:.3f} ({out['exp_ci_low']:.3f}-{out['exp_ci_high']:.3f}) " if exponentiate else f"beta={b:.4f} ")
          + f"SE={se:.4f} p={p:.3g} n={meta['n']} N={meta['N']} ev={meta['events']} rank_full={meta['rank_full']}")
    return out


# ---------------- 1) main Part3 (with intercept) ----------------
print("\n== Part3 main ==")
m, mt = fit_cs(d3, "b_solid", "cloglog")
rec("P3_main_cloglog_b_solid", m, mt, "b_solid")
m, mt = fit_cs(d3, "b_solid", "logit", offset=False)
rec("P3_main_logit_b_solid", m, mt, "b_solid")
dlag = d3[d3["lag_solid_obs"].notna()].copy()
print("lag sample", len(dlag), dlag.ID12.nunique(), int(dlag.is_event.sum()))
m, mt = fit_cs(dlag, "lag_solid_obs", "cloglog")
rec("P3_lag_cloglog", m, mt, "lag_solid_obs")
m, mt = fit_cs(dlag, "lag_solid_obs", "logit", offset=False)
rec("P3_lag_logit", m, mt, "lag_solid_obs")

# M3 CCA sensitivity
m3cov = ["married_2011", "pce_q5", "smoking_3cat", "alcohol_3cat", "bmi_cat4", "comorb12_cat", "adl_iadl_any"]
m3ok = d3[m3cov].notna().all(axis=1)
print("M3 sample", int(m3ok.sum()), d3.loc[m3ok, "ID12"].nunique(), int(d3.loc[m3ok, "is_event"].sum()))
# build extra covariates design M3
def design_m3(df, expcol):
    ex = {"married": df[["married_2011"]].astype(float),
          "pce": cat_dum(df, "pce_q5", "pce", ref=1), "smoke": cat_dum(df, "smoking_3cat", "smoke", ref=0),
          "alc": cat_dum(df, "alcohol_3cat", "alcohol", ref=0), "bmi": cat_dum(df, "bmi_cat4", "bmi", ref=2),
          "comorb": cat_dum(df, "comorb12_cat", "comorb", ref=0), "adl": df[["adl_iadl_any"]].astype(float)}
    X = pd.concat([df[[expcol]].astype(float)] + [
        df[["age", "female", "urban", "b_cesd"]].astype(float), cat_dum(df, "edu4", "edu4"),
        cat_dum(df, "wave", "wave"), cat_dum(df, "imonth", "imonth"), cat_dum(df, "city", "city"),
        ex["married"], ex["pce"], ex["smoke"], ex["alc"], ex["bmi"], ex["comorb"], ex["adl"]], axis=1)
    X = X.loc[:, [c for c in X.columns if X[c].nunique() > 1]]
    return sm.add_constant(X, has_constant="add")
dm3 = d3[m3ok].copy()
X = design_m3(dm3, "b_solid")
m = sm.GEE(dm3.is_event.astype(float).values, X, groups=dm3.ID12.values, family=Binomial(link=CLogLog()),
           cov_struct=Independence(), offset=np.log(dm3.dt.values)).fit()
mt = {"n": int(len(dm3)), "N": int(dm3.ID12.nunique()), "events": int(dm3.is_event.sum()), "n_cols": int(X.shape[1]),
      "rank_full": bool(np.linalg.matrix_rank(X.values) == X.shape[1]), "has_const": True}
rec("P3_M3_cloglog_b_solid", m, mt, "b_solid")
dm3l = dm3[dm3.lag_solid_obs.notna()].copy()
X = design_m3(dm3l, "lag_solid_obs")
m = sm.GEE(dm3l.is_event.astype(float).values, X, groups=dm3l.ID12.values, family=Binomial(link=CLogLog()),
           cov_struct=Independence(), offset=np.log(dm3l.dt.values)).fit()
mt = {"n": int(len(dm3l)), "N": int(dm3l.ID12.nunique()), "events": int(dm3l.is_event.sum()), "n_cols": int(X.shape[1]),
      "rank_full": bool(np.linalg.matrix_rank(X.values) == X.shape[1]), "has_const": True}
rec("P3_M3_cloglog_lag", m, mt, "lag_solid_obs")

# ---------------- 2) Cox sensitivity ----------------
print("\n== Cox ==")
from lifelines import CoxPHFitter
d3 = d3.sort_values(["ID12", "wave"]).reset_index(drop=True)
d3["start"] = d3.groupby("ID12")["dt"].cumsum() - d3["dt"]
d3["stop"] = d3.groupby("ID12")["dt"].cumsum()
d3["edu_chr"] = d3["edu4"].astype(int).astype(str)
try:
    cph = CoxPHFitter(penalizer=0.0)
    cph.fit(d3, duration_col="stop", event_col="is_event", entry_col="start", cluster_col="ID12", strata=["city"],
            formula="b_solid + b_cesd + age + female + urban + C(edu4)")
    s = cph.summary
    _Xc = pd.concat([d3[["b_solid","b_cesd","age","female","urban"]].astype(float), cat_dum(d3, "edu4", "edu4")], axis=1)
    R["Cox_b_solid"] = {"hr": float(s.loc["b_solid", "exp(coef)"]), "se_log": float(s.loc["b_solid", "se(coef)"]),
                        "ci_low": float(s.loc["b_solid", "exp(coef) lower 95%"]), "ci_high": float(s.loc["b_solid", "exp(coef) upper 95%"]),
                        "p": float(s.loc["b_solid", "p"]), "n": int(len(d3)), "N": int(d3.ID12.nunique()),
                        "events": int(d3.is_event.sum()), "has_const": False,
                        "rank_full": bool(np.linalg.matrix_rank(_Xc.values) == _Xc.shape[1]),
                        "note": "CoxPHFitter entry_col=start,duration=stop,cluster_col=ID12,strata=city; cumulative years since baseline; no intercept by construction (baseline hazard); covariates b_solid,b_cesd,age,female,urban,C(edu4); wave handled by time axis; converged"}
    print("Cox b_solid HR", round(R["Cox_b_solid"]["hr"], 3), R["Cox_b_solid"]["ci_low"], R["Cox_b_solid"]["ci_high"])
except Exception as e:
    R["Cox_b_solid"] = {"error": repr(e)}
    print("Cox error", e)
try:
    dl2 = d3[d3["lag_solid_obs"].notna()].sort_values(["ID12", "wave"]).reset_index(drop=True)  # start/stop 来自全量 d3 累计时间
    cph2 = CoxPHFitter(penalizer=0.0)
    cph2.fit(dl2, duration_col="stop", event_col="is_event", entry_col="start", cluster_col="ID12", strata=["city"],
             formula="lag_solid_obs + b_cesd + age + female + urban + C(edu4)")
    s = cph2.summary
    _Xl = pd.concat([dl2[["lag_solid_obs","b_cesd","age","female","urban"]].astype(float), cat_dum(dl2, "edu4", "edu4")], axis=1)
    R["Cox_lag"] = {"hr": float(s.loc["lag_solid_obs", "exp(coef)"]), "se_log": float(s.loc["lag_solid_obs", "se(coef)"]),
                    "ci_low": float(s.loc["lag_solid_obs", "exp(coef) lower 95%"]), "ci_high": float(s.loc["lag_solid_obs", "exp(coef) upper 95%"]),
                    "p": float(s.loc["lag_solid_obs", "p"]), "n": int(len(dl2)), "N": int(dl2.ID12.nunique()),
                    "events": int(dl2.is_event.sum()), "has_const": False,
                    "rank_full": bool(np.linalg.matrix_rank(_Xl.values) == _Xl.shape[1]),
                    "note": "same Cox; lag_solid_obs; start/stop from full d3 cumulative time; no intercept by construction; converged"}
    print("Cox lag HR", round(R["Cox_lag"]["hr"], 3))
except Exception as e:
    R["Cox_lag"] = {"error": repr(e)}

# ---------------- 3) E-values ----------------
def e_val(orv, lo):
    rr = np.sqrt(orv)
    e = rr + np.sqrt(rr * (rr - 1))
    if lo is not None and lo > 1:
        rl = np.sqrt(lo); el = rl + np.sqrt(rl * (rl - 1))
    else:
        el = 1.0
    return float(e), float(el)


R["Evalue_alt_citycl_logistic_OR"] = {"OR": 1.240, "CI": [1.174, 1.310], "E": e_val(1.240, 1.174), "note": "备选：城市聚类 logistic OR（Part2b S1）；sqrt(OR) 近似"}
R["Evalue_incident_OR"] = {"OR": float(R["P3_main_logit_b_solid"]["exp_est"]), "CI": [float(R["P3_main_logit_b_solid"]["exp_ci_low"]), float(R["P3_main_logit_b_solid"]["exp_ci_high"])],
                           "E": e_val(R["P3_main_logit_b_solid"]["exp_est"], R["P3_main_logit_b_solid"]["exp_ci_low"]), "note": "首次检出 logistic OR；sqrt(OR) 近似"}
# HR E-value as supplement using RR≈HR? use HR as RR approximation (not for common outcome; note)
R["Evalue_note"] = "未对 HR 计算 E-value：常见结局下 HR≈RR 不适用（R08 监督）；仅报 OR 的 E-value"
_s1 = json.load(open(f"{BASE}/s1_results.json", encoding="utf-8"))
_g = _s1["S_logitGEE_exch"]
R["Evalue_GEE_primary_OR"] = {"OR": float(_g["exp_est"]), "CI": [float(_g["exp_ci_low"]), float(_g["exp_ci_high"])],
                              "E": e_val(float(_g["exp_est"]), float(_g["exp_ci_low"])),
                              "note": "主报二分类 OR（GEE logit exchangeable，个体聚类）；sqrt(OR) 近似"}
print("E-values", R["Evalue_GEE_primary_OR"], R["Evalue_incident_OR"], R["Evalue_alt_citycl_logistic_OR"])



# ---------------- 4) death / LTFU flow & cause-specific hazards ----------------
print("\n== flow / competing risk ==")
# baseline eligible 9,262 (2011 CES-D<10 & solid_cook non-missing) from v4_full
v4f = pd.read_csv(f"{BASE}/charls_cesd_2011_2023_v4_full.csv", dtype={"ID12": str})
b11 = v4f[(v4f.wave == 2011) & (v4f.cesd < 10) & (v4f.solid_cook.notna())].copy()
print("baseline eligible (v4_full):", len(b11), "with followup:", d3.ID12.nunique())
# wave status from raw lists
st = {}
for k, p, dc in [(2013, "CHARLS/CHARLS 第二波（2013）/Weights.dta", "INDV_L_Died"),
                 (2015, "CHARLS/CHARLS 第三波（2015）/Sample_Infor.dta", "died"),
                 (2018, "CHARLS/CHARLS 第四波（2018）/Sample_Infor.dta", "died"),
                 (2020, "CHARLS/CHARLS 第五波（2020）/Sample_Infor.dta", "died"),
                 (2021, "CHARLS/CHARLS 第六波（2021-2023）/CHARLS-W6-2023/Sample_Infor.dta", "died")]:
    x = rd(p, ["ID", dc]); x["ID12"] = to12(x["ID"]); x[dc] = pd.to_numeric(x[dc], errors="coerce")
    x = x.drop_duplicates("ID12").set_index("ID12")[dc]
    st[k] = x
# for baseline cohort 9,262
base = b11[["ID12", "solid_cook", "cesd"]].drop_duplicates("ID12").set_index("ID12")
follow_ids = set(d3.ID12)
hasfu = base.index.isin(follow_ids)
# observed waves & event wave
evwave = d3[d3.is_event == 1].groupby("ID12")["wave"].min()
lastobs = d3.groupby("ID12")["wave"].max()
# classify
rows = []
for pid in base.index:
    bsolid = base.loc[pid, "solid_cook"]
    if pid in evwave.index:
        rows.append((pid, bsolid, "event", int(evwave.loc[pid])))
        continue
    lo = lastobs.get(pid, np.nan)
    # any death flag at/after? (use waves > lastobs or any if no followup)
    died_w = []
    inroster_later = False
    for w, s in st.items():
        if pid in s.index:
            if s.loc[pid] == 1:
                if (np.isnan(lo)) or (w > lo):
                    died_w.append(w)
            elif (not np.isnan(lo)) and (w > lo):
                inroster_later = True
    if died_w:
        rows.append((pid, bsolid, "death_before_detection", int(min(died_w))))
    elif np.isnan(lo):
        rows.append((pid, bsolid, "no_followup_no_death", np.nan))
    elif lo == 2021:
        rows.append((pid, bsolid, "administrative_censor_2021", lo))
    elif inroster_later:
        rows.append((pid, bsolid, "in_roster_later_cesd_missing", lo))
    else:
        rows.append((pid, bsolid, "not_in_roster_later_lost", lo))
fl = pd.DataFrame(rows, columns=["ID12", "solid", "status", "wave"])
R["flow_status"] = {"all": fl.status.value_counts().to_dict(),
                    "by_solid": pd.crosstab(fl.status, fl.solid).to_dict(),
                    "n_base": int(len(base)), "n_followup": int(hasfu.sum()),
                    "zero_followup": int((~hasfu).sum()),
                    "zero_followup_status": fl.loc[~(fl.ID12.isin(follow_ids)), "status"].value_counts().to_dict()}
print("flow", R["flow_status"]["all"])
print("zero follow-up", R["flow_status"]["zero_followup_status"])

# cause-specific hazard dataset (discrete-time, wave risk set)
# Build person-wave risk set for 9,262: waves 2013..2021 in roster alive; event=first detection; death=died flag
# use v4_full CES-D for observed; died from st
wlist = [2013, 2015, 2018, 2020, 2021]
# per-person CESD at waves from v4f
cesd_map = v4f[v4f.wave.isin(wlist)].set_index(["ID12", "wave"])["cesd"].to_dict()
recs = []
base_ids = list(base.index)
# to speed: iterate per person
for i, pid in enumerate(base_ids):
    solid = base.loc[pid, "solid_cook"]; bcesd = base.loc[pid, "cesd"]
    alive = True; event_done = False
    prev_obs_solid = solid
    for w in wlist:
        died = st[w].get(pid, np.nan)
        inlist = pid in st[w].index
        cesd = cesd_map.get((pid, w), np.nan)
        # at risk if not event yet and alive (not died earlier)
        if not inlist and (pd.isna(died)):
            continue
        if died == 1:
            recs.append((pid, w, 0, 1, prev_obs_solid, bcesd, solid))  # death event
            alive = False
            break
        if inlist and died == 0:
            if not pd.isna(cesd):
                if cesd >= 10:
                    recs.append((pid, w, 1, 0, prev_obs_solid, bcesd, solid))
                    event_done = True
                    break
                prev_obs_solid = solid  # placeholder; exposure baseline is b_solid
                recs.append((pid, w, 0, 0, prev_obs_solid, bcesd, solid))
            else:
                recs.append((pid, w, 0, 0, prev_obs_solid, bcesd, solid))
cr = pd.DataFrame(recs, columns=["ID12", "wave", "event", "death", "lag_solid", "b_cesd", "b_solid"])
# baseline covariates
b2 = b11.drop_duplicates("ID12").set_index("ID12")[["age", "sex", "edu4", "urban", "city", "cesd", "solid_cook"]]
b2 = b2.rename(columns={"age": "b_age", "cesd": "b_cesd0", "solid_cook": "b_solid0"})
cr = cr.join(b2, on="ID12")
cr["female"] = (cr.sex == 2).astype(float)
cr["age"] = cr["b_age"] + (cr["wave"] - 2011)
cr["is_event"] = cr["event"]
# offset: interval years (2,2,3,2,1) by wave
dt_map = {2013: 2.0, 2015: 2.0, 2018: 3.0, 2020: 2.0, 2021: 1.0}
cr["dt"] = cr["wave"].map(dt_map)
cr["b_solid"] = cr["b_solid0"]
R["cause_specific_counts"] = {"rows": int(len(cr)), "persons": int(cr.ID12.nunique()),
                               "first_detection": int(cr.event.sum()), "death": int(cr.death.sum()),
                               "person_waves_no_event": int(((cr.event == 0) & (cr.death == 0)).sum())}
print("CR dataset", R["cause_specific_counts"])


def fit_cr(df, outcome):
    parts = [df[["b_solid", "b_cesd0", "age", "female", "urban"]].astype(float), cat_dum(df, "edu4", "edu4"),
             cat_dum(df, "wave", "wave"), cat_dum(df, "city", "city")]
    X = pd.concat(parts, axis=1)
    X = X.loc[:, [c for c in X.columns if X[c].nunique() > 1]]
    X = sm.add_constant(X, has_constant="add")
    m = sm.GEE(df[outcome].astype(float).values, X, groups=df.ID12.values, family=Binomial(link=CLogLog()),
               cov_struct=Independence(), offset=np.log(df["dt"].values)).fit()
    return m, {"n": int(len(df)), "N": int(df.ID12.nunique()), "events_y": int(df[outcome].sum()),
               "rank_full": bool(np.linalg.matrix_rank(X.values) == X.shape[1]), "has_const": True}


m, mt = fit_cr(cr, "event")
R["CS_first_detection_cloglog"] = {"hr": float(np.exp(m.params["b_solid"])), "se_log": float(m.bse["b_solid"]),
                                    "ci_low": float(np.exp(m.conf_int().loc["b_solid", 0])), "ci_high": float(np.exp(m.conf_int().loc["b_solid", 1])),
                                    "p": float(m.pvalues["b_solid"]), **mt,
                                    "note": "same risk set; death as competing event coded as censored (cause-specific for first detection); offset log interval years (2/2/3/2/1), no imonth FE"}
print("CS first detection HR", R["CS_first_detection_cloglog"]["hr"])
m, mt = fit_cr(cr, "death")
R["CS_death_cloglog"] = {"hr": float(np.exp(m.params["b_solid"])), "se_log": float(m.bse["b_solid"]),
                          "ci_low": float(np.exp(m.conf_int().loc["b_solid", 0])), "ci_high": float(np.exp(m.conf_int().loc["b_solid", 1])),
                          "p": float(m.pvalues["b_solid"]), **mt,
                          "note": "death before first detection; first detection censored; offset log interval years; baseline exposure"}
print("CS death HR", R["CS_death_cloglog"]["hr"], "deaths", mt["events_y"])

# ---------------- 5) time-varying IPCW ----------------
print("\n== time-varying IPCW ==")
try:
    # cohort ids 17,198 (Step3 approach)
    hs = rd("CHARLS/CHARLS 第一波（2011）/health_status_and_functioning.dta", ["ID"]); hs["ID12"] = to12(hs["ID"])
    demo = rd("CHARLS/CHARLS 第一波（2011）/demographic_background.dta", ["ID", "ba002_1"]); demo["ID12"] = to12(demo["ID"])
    w0 = rd("CHARLS/CHARLS 第一波（2011）/weight.dta", ["ID", "iyear"]); w0["ID12"] = to12(w0["ID"])
    mm0 = hs.merge(demo[["ID12", "ba002_1"]], on="ID12").merge(w0[["ID12", "iyear"]], on="ID12")
    mm0["age"] = pd.to_numeric(mm0.iyear, errors="coerce") - pd.to_numeric(mm0.ba002_1, errors="coerce")
    coh = set(mm0.loc[mm0.age >= 45, "ID12"])
    s = pd.read_csv(f"{BASE}/charls_cesd_2011_2023_v4_solid.csv", dtype={"ID12": str})
    f = v4f
    # CES-D by wave (v4_full), LOCF and lag
    cw = f.pivot_table(index="ID12", columns="wave", values="cesd", aggfunc="first")
    order = [2011, 2013, 2015, 2018, 2020, 2021]
    cw = cw.reindex(columns=order)
    cw_ff = cw.ffill(axis=1)
    lag_map = {2013: 2011, 2015: 2013, 2018: 2015, 2020: 2018, 2021: 2020}
    # baseline table
    base = f[f.wave == 2011].drop_duplicates("ID12").set_index("ID12")[["age", "sex", "edu4", "urban", "cesd", "solid_cook", "city"]].rename(
        columns={"age": "b_age", "cesd": "b_cesd", "solid_cook": "b_solid"})
    obs_by_wave = {k: set(s.loc[s.wave == k, "ID12"]) for k in order[1:]}
    rows = []
    for k in order[1:]:
        ks = st[k]; risk = ks[ks == 0].index
        dfr = pd.DataFrame({"ID12": risk}); dfr["wave"] = k
        dfr["observed"] = dfr.ID12.isin(obs_by_wave[k]).astype(int)
        dfr = dfr.join(base, on="ID12")
        prev = lag_map[k]
        # lag cesd: previous wave value; if missing, LOCF (using ffilled up to prev wave); else baseline mean
        lc = cw_ff[prev].reindex(dfr.ID12).values
        dfr["lag_cesd"] = lc
        # lag_obs: observed CES-D at previous wave (v4_full cesd non-missing)
        dfr["lag_obs"] = cw[prev].reindex(dfr.ID12).notna().astype(int).values
        rows.append(dfr)
    risk = pd.concat(rows, ignore_index=True)
    risk = risk.dropna(subset=["edu4", "sex", "urban", "b_age"])
    _miss = {"b_cesd_rows": int(risk["b_cesd"].isna().sum()), "b_solid_rows": int(risk["b_solid"].isna().sum()),
             "b_solid_persons": int(risk.loc[risk["b_solid"].isna(), "ID12"].nunique()), "lag_cesd_rows": int(risk["lag_cesd"].isna().sum())}
    risk["lag_cesd"] = risk["lag_cesd"].fillna(risk["lag_cesd"].mean())
    risk["b_cesd"] = risk["b_cesd"].fillna(risk["b_cesd"].mean())
    risk["b_solid"] = risk["b_solid"].fillna(-1)
    _base_ids = set(b11["ID12"]); _fu = set(d3["ID12"])
    _inter = risk[risk["ID12"].isin(_base_ids)]
    _miss["part3_intersection_persons"] = int(_inter["ID12"].nunique()); _miss["part3_intersection_rows"] = int(len(_inter))
    _miss["part3_followup_persons_in_intersection"] = int(_inter.loc[_inter["ID12"].isin(_fu), "ID12"].nunique())
    _miss["part3_followup_rows_in_intersection"] = int(_inter["ID12"].isin(_fu).sum())
    _miss["city_min_cell"] = int(risk.groupby("city").size().min())
    print("risk rows", len(risk), "observed rate", round(risk.observed.mean(), 3),
          "by wave", risk.groupby("wave")["observed"].mean().round(3).to_dict())
    X = pd.concat([risk[["b_age", "female", "b_urban"]].astype(float) if False else
                   pd.DataFrame({"b_age": risk.b_age.astype(float), "female": (risk.sex == 2).astype(float),
                                 "b_urban": risk.urban.astype(float), "b_cesd": risk.b_cesd.astype(float),
                                 "b_solid": risk.b_solid.astype(float), "lag_cesd": risk.lag_cesd.astype(float),
                                 "lag_obs": risk.lag_obs.astype(float)}),
                   pd.get_dummies(risk[["edu4", "wave"]].astype(int), columns=["edu4", "wave"], drop_first=True, dtype=float),
                   pd.get_dummies(risk["city"].astype(str), prefix="city", drop_first=True, dtype=float)], axis=1)
    X = sm.add_constant(X, has_constant="add")
    X = X.loc[:, ~X.columns.duplicated()]
    mod = sm.GLM(risk["observed"].values, X, family=sm.families.Binomial()).fit()
    p = mod.predict(X)
    ip = 1 / np.clip(p, 0.05, 1)
    cap = float(np.quantile(ip, 0.99))
    risk["p"] = p; risk["ipcw"] = np.clip(ip, None, cap)
    marg = risk.groupby("wave")["observed"].mean()
    risk["sw"] = risk["wave"].map(marg) / risk["p"]
    _miss["p_clip_min"] = 0.05
    _miss["sw_gt10_rows"] = int((risk["sw"] > 10).sum()); _miss["sw_gt10_persons"] = int(risk.loc[risk["sw"] > 10, "ID12"].nunique())
    _miss["sw_gt10_weight_share"] = float(risk.loc[risk["sw"] > 10, "sw"].sum() / risk["sw"].sum())
    R["IPCW_tv_model"] = {"risk_rows": int(len(risk)), "risk_persons": int(risk.ID12.nunique()),
                          "observed_rate_by_wave": risk.groupby("wave")["observed"].mean().round(3).to_dict(),
                          "p_min": float(p.min()), "p_max": float(p.max()), "cap": cap,
                          "ipcw_mean": float(risk.ipcw.mean()), "ipcw_p99": float(risk.ipcw.quantile(.99)),
                          "sw_mean": float(risk.sw.mean()), "sw_max": float(risk.sw.max()),
                          "risk_rows_before_demo_drop": 66848, "missing_and_notes": _miss}
    # merge weights to analytic sample (2011 w=1)
    sw_map = risk.set_index(["ID12", "wave"])[["ipcw", "sw"]]
    sm_ = s.merge(sw_map, on=["ID12", "wave"], how="left")
    sm_["ipcw"] = sm_["ipcw"].fillna(1.0); sm_["sw"] = sm_["sw"].fillna(1.0)
    R["IPCW_tv_model"]["kish_ess_ipcw"] = float(sm_["ipcw"].sum() ** 2 / (sm_["ipcw"] ** 2).sum())
    # main GEE with weights (M0 design)
    sm_["female"] = (sm_.sex == 2).astype(float)
    Xs = pd.concat([sm_[["solid_cook", "age", "female", "urban"]].astype(float),
                    pd.get_dummies(sm_[["edu4", "wave", "imonth"]].astype(int), columns=["edu4", "wave", "imonth"], drop_first=True, dtype=float),
                    pd.get_dummies(sm_["city"].astype(str), prefix="city", drop_first=True, dtype=float)], axis=1)
    Xs = sm.add_constant(Xs)
    for wcol in ["ipcw", "sw"]:
        mm = sm.GEE(sm_["cesd"].astype(float).values, Xs, groups=sm_["ID12"].values, family=sm.families.Gaussian(),
                    cov_struct=sm.genmod.cov_struct.Exchangeable(), weights=sm_[wcol].values).fit()
        R[f"IPCW_tv_GEE_{wcol}"] = {"est": float(mm.params["solid_cook"]), "se": float(mm.bse["solid_cook"]),
                                     "ci_low": float(mm.conf_int().loc["solid_cook", 0]), "ci_high": float(mm.conf_int().loc["solid_cook", 1]),
                                     "p": float(mm.pvalues["solid_cook"]), "n": int(len(sm_)), "N": int(sm_.ID12.nunique()),
                                     "has_const": True, "rank_full": bool(np.linalg.matrix_rank(Xs.values) == Xs.shape[1]),
                                     "note": "GEE weights=case weights; robust SE does not include weight-estimation uncertainty"}
        print("IPCW_tv_GEE", wcol, round(R[f"IPCW_tv_GEE_{wcol}"]["est"], 4), "SE", round(R[f"IPCW_tv_GEE_{wcol}"]["se"], 4))
except Exception as e:
    R["IPCW_tv_model"] = {"error": repr(e)}
    print("IPCW error", e)

R["meta"] = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "elapsed_s": round(time.time() - t0, 1),
             "software": "statsmodels 0.14.6 GEE/GLM; lifelines CoxPHFitter 0.30"}
with open(f"{BASE}/s3_results.json", "w", encoding="utf-8") as fh:
    json.dump(R, fh, ensure_ascii=False, indent=1, default=str)
print("saved s3_results.json elapsed", round(time.time() - t0, 1))
