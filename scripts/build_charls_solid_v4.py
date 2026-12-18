# -*- coding: utf-8 -*-
"""
CHARLS 2011-2023 固体燃料 x 抑郁 —— v4 构建脚本（按 REF42 指导返工）
- 2011 固定队列（2011 基线 age>=45），2020+ 剔除 2011 后新入者
- wave6（2021-2023）按 Sample_Infor.res_wave 保留每人唯一一条，wave 记为 6 水平
- 人口学用 2011 基线：birthyear=ba002_1（统一 age=iyear-birthyear）、sex=rgender、edu=bd001（4 类）
- 燃料：solid_cook = i022/hb040 in {1 煤, 6 秸秆木柴}；clean = 2/4/5（+3 沼气 +7 太阳能）
  不烧饭 → 0（非固体）；其他 → 缺失
- 时变累积暴露：cum_solid_prior = 之前波次（t 之前）solid_cook==1 的波数；
                cum_solid_incl  = 含当波；ns_cat_prior = 0/1/2/>=3
"""
import os
import json
import zipfile, io
import numpy as np
import pandas as pd

BASE = os.environ.get("CHARLS_BASE", ".")
Z = os.environ.get("CHARLS_RAW_ZIP", "charls_raw.zip")
z = zipfile.ZipFile(Z)


def rd(path, cols=None):
    return pd.read_stata(io.BytesIO(z.read(path)), convert_categoricals=False, columns=cols)


def to12(s):
    s = pd.Series(s).astype(str).str.replace(r"\.0$", "", regex=True)
    out = np.where(s.str.len() == 11, s.str[:7] + s.str[7:9] + "0" + s.str[9:11], s)
    return pd.Series(out, index=s.index)


def score_cesd(df, items, rev):
    for it in items:
        v = pd.to_numeric(df[it], errors="coerce")
        v = v.where(v.isin([1, 2, 3, 4])) - 1
        df[it] = v
    for it in rev:
        df[it] = 3 - df[it]
    df["cesd"] = df[items].sum(axis=1, min_count=10)
    df.loc[df[items].isna().any(axis=1), "cesd"] = np.nan
    df["cesd_ge10"] = (df["cesd"] >= 10).astype(float)
    df.loc[df["cesd"].isna(), "cesd_ge10"] = np.nan
    return df


# ---------- 1) CES-D by wave ----------
cesd_specs = [
    (2011, "CHARLS/CHARLS 第一波（2011）/health_status_and_functioning.dta",
     [f"dc0{i:02d}" for i in range(9, 19)], ["dc013", "dc016"]),
    (2013, "CHARLS/CHARLS 第二波（2013）/Health_Status_and_Functioning.dta",
     [f"dc0{i:02d}" for i in range(9, 19)], ["dc013", "dc016"]),
    (2015, "CHARLS/CHARLS 第三波（2015）/Health_Status_and_Functioning.dta",
     [f"dc0{i:02d}" for i in range(9, 19)], ["dc013", "dc016"]),
    (2018, "CHARLS/CHARLS 第四波（2018）/Cognition.dta",
     [f"dc0{i:02d}" for i in range(9, 19)], ["dc013", "dc016"]),
    (2020, "CHARLS/CHARLS 第五波（2020）/Health_Status_and_Functioning.dta",
     [f"dc0{i:02d}" for i in range(16, 26)], ["dc020", "dc023"]),
    (2021, "CHARLS/CHARLS 第六波（2021-2023）/CHARLS-W6-2021/Cognition_Depression.dta",
     [f"dc0{i:02d}" for i in range(51, 61)], ["dc055", "dc058"]),
    (2022, "CHARLS/CHARLS 第六波（2021-2023）/CHARLS-W6-2022/Cognition_Depression.dta",
     [f"dc0{i:02d}" for i in range(51, 61)], ["dc055", "dc058"]),
    (2023, "CHARLS/CHARLS 第六波（2021-2023）/CHARLS-W6-2023/Cognition_Depression.dta",
     [f"dc0{i:02d}" for i in range(51, 61)], ["dc055", "dc058"]),
]

ces_frames = []
for y, path, items, rev in cesd_specs:
    d = rd(path, ["ID"] + items)
    d["ID12"] = to12(d["ID"])
    d = d.drop(columns=["ID"])
    d = score_cesd(d, items, rev)
    d["year_file"] = y
    d["wave"] = y  # 暂时；wave6 下面统一改 2021
    ces_frames.append(d[["ID12", "year_file", "wave", "cesd", "cesd_ge10"]])
    print("CESD", y, len(d), "nonmissing", int(d["cesd"].notna().sum()))

ces = pd.concat(ces_frames, ignore_index=True)

# 2013–2018: use their own iyear/imonth; wave6: use Sample_Infor res_wave, iyear, imonth
date_specs = {
    2011: ("CHARLS/CHARLS 第一波（2011）/weight.dta", ["ID", "iyear", "imonth"]),
    2013: ("CHARLS/CHARLS 第二波（2013）/Weights.dta", ["ID", "iyear", "imonth"]),
    2015: ("CHARLS/CHARLS 第三波（2015）/Sample_Infor.dta", ["ID", "iyear", "imonth"]),
    2018: ("CHARLS/CHARLS 第四波（2018）/Sample_Infor.dta", ["ID", "iyear", "imonth"]),
    2020: ("CHARLS/CHARLS 第五波（2020）/Sample_Infor.dta", ["ID", "iyear", "imonth"]),
}
dates = []
for y, (path, cols) in date_specs.items():
    d = rd(path, cols)
    d["ID12"] = to12(d["ID"])
    d["iyear"] = pd.to_numeric(d["iyear"], errors="coerce")
    d["imonth"] = pd.to_numeric(d["imonth"], errors="coerce")
    dates.append(d[["ID12", "iyear", "imonth"]].assign(wave=y))
dates = pd.concat(dates, ignore_index=True)

# wave6 sample info: res_wave + iyear/imonth (+ died)
w6_si = rd("CHARLS/CHARLS 第六波（2021-2023）/CHARLS-W6-2023/Sample_Infor.dta",
           ["ID", "res_wave", "iyear", "imonth", "crosssection", "died"])
w6_si["ID12"] = to12(w6_si["ID"])
w6_si["res_wave"] = pd.to_numeric(w6_si["res_wave"], errors="coerce")
w6_si["iyear"] = pd.to_numeric(w6_si["iyear"], errors="coerce")
w6_si["imonth"] = pd.to_numeric(w6_si["imonth"], errors="coerce")

# wave6 CESD: keep only the file-year record matching res_wave
c6 = ces[ces["year_file"].isin([2021, 2022, 2023])].copy()
c6 = c6.merge(w6_si[["ID12", "res_wave", "iyear", "imonth"]], on="ID12", how="left")
n_before = len(c6)
c6 = c6[c6["year_file"] == c6["res_wave"]].copy()
print("wave6: before res_wave filter", n_before, "after", len(c6), "unique", c6["ID12"].nunique())
c6 = c6[["ID12", "year_file", "wave", "cesd", "cesd_ge10", "iyear", "imonth"]]

ces_other = ces[~ces["year_file"].isin([2021, 2022, 2023])].copy()
ces_other = ces_other.merge(dates, on=["ID12", "wave"], how="left")
ces_other = ces_other[["ID12", "year_file", "wave", "cesd", "cesd_ge10", "iyear", "imonth"]]

ces_all = pd.concat([ces_other, c6], ignore_index=True)
print("CES-D all after wave6 dedupe:", len(ces_all), ces_all["ID12"].nunique(),
      "| dup (ID12,wave):", ces_all.duplicated(["ID12", "wave"]).sum())

# ---------- 2) fuel exposure by wave ----------
def classify_cook(code, y):
    """solid=1, clean/do-not-cook=0, other/missing=NaN"""
    if pd.isna(code):
        return np.nan
    c = int(code)
    if c in (1, 6):
        return 1.0
    if y <= 2015:
        return 0.0 if c in (2, 3, 4, 5) else np.nan   # 7 other -> nan
    if y == 2018:
        return 0.0 if c in (2, 3, 4, 5, 8) else np.nan  # 8 do not cook -> 0; 7 other
    # 2020+ / hb040: 1-9
    return 0.0 if c in (2, 3, 4, 5, 7, 9) else np.nan   # 7 solar, 9 do not cook -> 0; 8 others -> nan


def classify_heat(code):
    """solid=1, clean/no-heat=0, other/missing=NaN"""
    if pd.isna(code):
        return np.nan
    c = int(code)
    if c in (2, 6):
        return 1.0
    if c in (1, 3, 4, 5):
        return 0.0
    if c == 8:  # do not heating (2018/2020+/hb039)
        return 0.0
    return np.nan  # 7 other


fuel_specs = {
    2011: ("CHARLS/CHARLS 第一波（2011）/housing_characteristics.dta", "householdID", "i022", "i021"),
    2013: ("CHARLS/CHARLS 第二波（2013）/Housing_Characteristics.dta", "householdID", "i022", "i021"),
    2015: ("CHARLS/CHARLS 第三波（2015）/Housing_Characteristics.dta", "householdID", "i022", "i021"),
    2018: ("CHARLS/CHARLS 第四波（2018）/Housing.dta", "householdID", "i022_w4", "i021_w4"),
    2020: ("CHARLS/CHARLS 第五波（2020）/Household_Income.dta", "householdID", "i021", "i020"),
    2021: ("CHARLS/CHARLS 第六波（2021-2023）/CHARLS-W6-2021/Housing.dta", "householdID", "hb040", "hb039"),
    2022: ("CHARLS/CHARLS 第六波（2021-2023）/CHARLS-W6-2022/Housing.dta", "householdID", "hb040", "hb039"),
    2023: ("CHARLS/CHARLS 第六波（2021-2023）/CHARLS-W6-2023/Housing.dta", "householdID", "hb040", "hb039"),
}
fuel_frames = []
for y, (path, hhcol, cook, heat) in fuel_specs.items():
    d = rd(path, [hhcol, cook, heat])
    d = d.rename(columns={hhcol: "hh", cook: "cook_code", heat: "heat_code"})
    d["hh"] = d["hh"].astype(str).str.strip()
    d["wave"] = y
    d["solid_cook"] = d["cook_code"].map(lambda c: classify_cook(c, y))
    d["solid_heat"] = d["heat_code"].map(classify_heat)
    fuel_frames.append(d[["hh", "wave", "cook_code", "heat_code", "solid_cook", "solid_heat"]])
fuel = pd.concat(fuel_frames, ignore_index=True)
print("fuel rows", len(fuel), "dup hh+wave", fuel.duplicated(["hh", "wave"]).sum())
print("fuel solid_cook by wave:")
print(fuel.groupby("wave")["solid_cook"].agg(["count", "mean"]).round(3))

# attach to CES-D records via hh prefix
ces_all["hh"] = np.where(ces_all["year_file"] == 2011, ces_all["ID12"].str[:9], ces_all["ID12"].str[:10])
fuel = fuel.rename(columns={"wave": "year_file"})
ces_all = ces_all.merge(fuel, on=["hh", "year_file"], how="left")
ces_all = ces_all.drop(columns=["hh"])
# 模型用 wave：第六轮三年归一为 2021；year_file 保留原始文件年份
ces_all["wave"] = np.where(ces_all["year_file"].isin([2021, 2022, 2023]), 2021, ces_all["year_file"])

# ---------- 3) 2011 baseline demographics (fixed for cohort) ----------
demo = rd("CHARLS/CHARLS 第一波（2011）/demographic_background.dta",
          ["ID", "communityID", "ba002_1", "rgender", "bd001", "be001"])
demo["ID12"] = to12(demo["ID"])
demo["birthyear"] = pd.to_numeric(demo["ba002_1"], errors="coerce")
demo["sex"] = pd.to_numeric(demo["rgender"], errors="coerce")
demo["sex"] = demo["sex"].where(demo["sex"].isin([1, 2]))
demo["edu_orig"] = pd.to_numeric(demo["bd001"], errors="coerce")

def edu4(x):
    if pd.isna(x):
        return np.nan
    x = int(x)
    if x == 1:
        return 1.0   # 文盲
    if x in (2, 3, 4):
        return 2.0   # 小学及以下（含私塾）
    if x == 5:
        return 3.0   # 初中
    if x >= 6:
        return 4.0   # 高中及以上
    return np.nan

demo["edu4"] = demo["edu_orig"].map(edu4)
demo["marital"] = pd.to_numeric(demo["be001"], errors="coerce")
demo = demo.drop(columns=["ID"])

psu = rd("CHARLS/CHARLS 第一波（2011）/psu.dta", ["communityID", "province", "city", "urban_nbs"])
psu["communityID"] = psu["communityID"].astype(str).str.strip()
psu["city"] = psu["city"].astype(str).str.replace("市", "", regex=False)
psu["urban"] = pd.to_numeric(psu["urban_nbs"], errors="coerce")
psu = psu[["communityID", "province", "city", "urban"]]

ces_all = ces_all.merge(demo[["ID12", "birthyear", "sex", "edu_orig", "edu4", "marital", "communityID"]],
                        on="ID12", how="left")
ces_all["communityID"] = ces_all["communityID"].astype(str).str.strip()
ces_all = ces_all.merge(psu, on="communityID", how="left")
ces_all["age"] = ces_all["iyear"] - ces_all["birthyear"]

# ---------- 4) cohort restriction: 2011 baseline age>=45 ----------
base = ces_all[ces_all["wave"] == 2011].copy()
base_ids = set(base.loc[base["age"] >= 45, "ID12"])
print("2011 records", len(base), "| age>=45:", (base["age"] >= 45).sum(),
      "persons:", len(base_ids))

cohort = ces_all[ces_all["ID12"].isin(base_ids)].copy()
print("cohort records total:", len(cohort), "persons:", cohort["ID12"].nunique())
print(cohort.groupby("wave").size().to_dict())

# ---------- 5) time-varying cumulative exposure ----------
cohort = cohort.sort_values(["ID12", "wave"]).reset_index(drop=True)
# solid 波数：仅数 solid==1 的波；缺失波不计为固体，但另用 n_obs_prior 记可观测既往波数
cohort["solid01"] = (cohort["solid_cook"] == 1).astype(float)
cohort["obs01"] = cohort["solid_cook"].notna().astype(float)
g = cohort.groupby("ID12")
cohort["cum_solid_incl"] = g["solid01"].cumsum()
cohort["n_obs_incl"] = g["obs01"].cumsum()
cohort["cum_solid_prior"] = g["cum_solid_incl"].shift(1).fillna(0.0)
cohort["n_obs_prior"] = g["n_obs_incl"].shift(1).fillna(0.0)
cohort["ns_cat_prior"] = np.where(cohort["cum_solid_prior"] >= 3, 3, cohort["cum_solid_prior"]).astype(int)
# 时间顺序检查：iyear 是否随 wave 单调递增
srt = cohort.sort_values(["ID12", "wave"])
srt["_ym"] = srt["iyear"] * 12 + srt["imonth"].fillna(0)
bad_order = (srt.groupby("ID12")["_ym"].diff() < 0).sum()
print("non-monotonic interview date in wave order:", int(bad_order))

print("cum_solid_prior distribution:", cohort["cum_solid_prior"].value_counts().sort_index().to_dict())

# ---------- 6) analysis sample (complete cases) ----------
cov_ok = cohort[["age", "sex", "edu4", "urban", "city", "imonth"]].notna().all(axis=1)
an = cohort[cov_ok].copy()
print("complete covariates:", len(an), "persons:", an["ID12"].nunique())

flow = {
    "2011_base_records": int(len(base)),
    "2011_base_age45_records": int((base["age"] >= 45).sum()),
    "2011_base_age45_persons": int(len(base_ids)),
    "cohort_all_records": int(len(cohort)),
    "cohort_all_persons": int(cohort["ID12"].nunique()),
    "complete_cov_records": int(len(an)),
    "complete_cov_persons": int(an["ID12"].nunique()),
    "cesd_nonmissing": int(an["cesd"].notna().sum()),
    "solidcook_nonmissing": int(an["solid_cook"].notna().sum()),
    "both_nonmissing": int((an["cesd"].notna() & an["solid_cook"].notna()).sum()),
}
print(flow)
an.to_csv(f"{BASE}/charls_cesd_2011_2023_v4_full.csv", index=False)
print("saved charls_cesd_2011_2023_v4_full.csv", an.shape)

# final analytic file: CES-D + solid_cook 非缺失
an2 = an[an["cesd"].notna() & an["solid_cook"].notna()].copy()
an2.to_csv(f"{BASE}/charls_cesd_2011_2023_v4_solid.csv", index=False)
print("saved charls_cesd_2011_2023_v4_solid.csv", an2.shape, an2["ID12"].nunique())
flow["final_analytic_records"] = int(len(an2))
flow["final_analytic_persons"] = int(an2["ID12"].nunique())
with open(f"{BASE}/flow_counts.json", "w", encoding="utf-8") as fh:
    json.dump(flow, fh, ensure_ascii=False, indent=2)
print("saved flow_counts.json", flow)
print(an2.groupby("wave").agg(n=("ID12", "size"), cesd=("cesd", "mean")).round(2))
