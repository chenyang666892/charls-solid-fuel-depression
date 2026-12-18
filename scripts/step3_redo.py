# -*- coding: utf-8 -*-
"""Step 3 修订：按 Step 4 的逐波风险集重做 IPCW；PSU 只改方差汇总（sandwich）。"""
import os
import json
import zipfile, io
import numpy as np
import pandas as pd
import statsmodels.api as sm

BASE = os.environ.get("CHARLS_BASE", ".")
Z = os.environ.get("CHARLS_RAW_ZIP", "charls_raw.zip")
z = zipfile.ZipFile(Z)


def rd(p, cols=None):
    return pd.read_stata(io.BytesIO(z.read(p)), convert_categoricals=False, columns=cols)


def to12(s):
    s = pd.Series(s).astype(str).str.replace(r"\.0$", "", regex=True)
    return pd.Series(np.where(s.str.len() == 11, s.str[:7] + s.str[7:9] + "0" + s.str[9:11], s), index=s.index)


# cohort ids
hs = rd("CHARLS/CHARLS 第一波（2011）/health_status_and_functioning.dta", ["ID"]); hs["ID12"] = to12(hs["ID"])
demo = rd("CHARLS/CHARLS 第一波（2011）/demographic_background.dta", ["ID", "ba002_1"]); demo["ID12"] = to12(demo["ID"])
w = rd("CHARLS/CHARLS 第一波（2011）/weight.dta", ["ID", "iyear"]); w["ID12"] = to12(w["ID"])
mm = hs.merge(demo[["ID12", "ba002_1"]], on="ID12").merge(w[["ID12", "iyear"]], on="ID12")
mm["age"] = pd.to_numeric(mm.iyear, errors="coerce") - pd.to_numeric(mm.ba002_1, errors="coerce")
coh = set(mm.loc[mm.age >= 45, "ID12"])

# per-wave list/died status
st = {}
for k, p, dc in [(2013, "CHARLS/CHARLS 第二波（2013）/Weights.dta", "INDV_L_Died"),
                 (2015, "CHARLS/CHARLS 第三波（2015）/Sample_Infor.dta", "died"),
                 (2018, "CHARLS/CHARLS 第四波（2018）/Sample_Infor.dta", "died"),
                 (2020, "CHARLS/CHARLS 第五波（2020）/Sample_Infor.dta", "died"),
                 (2021, "CHARLS/CHARLS 第六波（2021-2023）/CHARLS-W6-2023/Sample_Infor.dta", "died")]:
    d = rd(p, ["ID", dc]); d["ID12"] = to12(d["ID"])
    d = d[d.ID12.isin(coh)]
    st[k] = d.set_index("ID12")[dc]

f = pd.read_csv(f"{BASE}/charls_cesd_2011_2023_v4_full.csv", dtype={"ID12": str})
s = pd.read_csv(f"{BASE}/charls_cesd_2011_2023_v4_solid.csv", dtype={"ID12": str})
base = f[f.wave == 2011].set_index("ID12")[["age", "sex", "edu4", "urban", "cesd", "solid_cook"]].rename(
    columns={"age": "b_age", "cesd": "b_cesd", "solid_cook": "b_solid"})

rows = []
for k in [2013, 2015, 2018, 2020, 2021]:
    ks = st[k]
    risk = ks[ks == 0].index
    obs = set(s.loc[s.wave == k, "ID12"])
    df = pd.DataFrame({"ID12": risk}); df["wave"] = k
    df["observed"] = df.ID12.isin(obs).astype(int)
    df = df.join(base, on="ID12")
    rows.append(df)
risk_df = pd.concat(rows, ignore_index=True)
print("risk rows before demo drop", len(risk_df)); risk_df = risk_df.dropna(subset=["edu4", "sex", "urban", "b_age"])
print("risk rows", len(risk_df), "observed rate", round(risk_df["observed"].mean(), 3))
print(risk_df.groupby("wave")["observed"].mean().round(3).to_dict())

X = pd.get_dummies(risk_df[["edu4", "wave"]].astype(int), columns=["edu4", "wave"], drop_first=True, dtype=float)
X["b_age"] = risk_df.b_age.values
X["female"] = (risk_df.sex == 2).astype(float).values
X["b_urban"] = risk_df.urban.values
X["b_cesd"] = risk_df.b_cesd.fillna(risk_df.b_cesd.mean()).values
X["b_solid"] = risk_df.b_solid.fillna(-1).values
X = sm.add_constant(X)
mod = sm.GLM(risk_df["observed"].values, X, family=sm.families.Binomial()).fit()
p = mod.predict(X)
print("p describe", pd.Series(p).describe().round(3).to_dict())
ip = 1 / np.clip(p, 0.05, 1)
cap = np.quantile(ip, 0.99)
risk_df["p"] = p
risk_df["ipcw"] = np.clip(ip, None, cap)
marg = risk_df.groupby("wave")["observed"].mean()
risk_df["sw"] = risk_df.apply(lambda r: marg[r.wave] / r.p, axis=1)
print("ipcw", risk_df.ipcw.describe().round(2).to_dict(), "cap", round(cap, 2))
print("sw", risk_df.sw.describe().round(2).to_dict())

s = s.merge(risk_df[["ID12", "wave", "ipcw", "sw"]], on=["ID12", "wave"], how="left")
print("missing ipcw in s (2013+):", s.loc[s.wave >= 2013, "ipcw"].isna().sum())
s["ipcw"] = s.ipcw.fillna(1.0); s["sw"] = s.sw.fillna(1.0)
print("Kish ESS ipcw", round(s.ipcw.sum() ** 2 / (s.ipcw ** 2).sum(), 0), "of", len(s))
s.to_csv(f"{BASE}/charls_cesd_2011_2023_v4_solid_ipcw.csv", index=False)
meta = {"risk_records": int(len(risk_df)), "risk_persons": int(risk_df["ID12"].nunique()),
        "observed_rate": float(risk_df["observed"].mean()),
        "p_min": float(risk_df["p"].min()), "p_max": float(risk_df["p"].max()),
        "ipcw_cap": float(cap), "ipcw_mean": float(risk_df["ipcw"].mean()),
        "ipcw_p99": float(risk_df["ipcw"].quantile(0.99)), "sw_max": float(risk_df["sw"].max()),
        "kish_ess_ipcw": float(s["ipcw"].sum() ** 2 / (s["ipcw"] ** 2).sum()),
        "n": int(len(s)), "N": int(s["ID12"].nunique()),
        "note": "step3_redo.py baseline-predictor IPCW (older Step 3 sensitivity); the manuscript time-varying IPCW is in s3_results.json[IPCW_tv_model]"}
with open(f"{BASE}/step3_ipcw_baseline_meta.json", "w", encoding="utf-8") as fh:
    json.dump(meta, fh, ensure_ascii=False, indent=2)
print("saved")
print("saved step3_ipcw_baseline_meta.json", meta)
