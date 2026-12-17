# -*- coding: utf-8 -*-
"""S1 MICE 准备：个体级 16,515 人（2011 基线）插补输入表 s1_mice_input.csv。
插补预测因子（GPT S1 监督修订后的「仅基线」方案）：
  - 目标（只插补新增协变量）：smoking_3cat, alcohol_3cat, bmi_cont, comorb12_cat, adl_iadl_any, pce_log
  - 预测因子：age2011, female, edu4, urban, north, province, 基线 CES-D (2011), 基线 solid_cook (2011),
    辅助变量 waist (qm002, 2011), srh（自评健康，2011）
  - 不使用随访结局均值（按 GPT 监督：base scheme 仅基线；随访辅助只作敏感性，不做）
"""
import os
import zipfile, io
import numpy as np
import pandas as pd

BASE = os.environ.get("CHARLS_BASE", ".")
Z = os.environ.get("CHARLS_RAW_ZIP", "charls_raw.zip")
z = zipfile.ZipFile(Z)


def rd(p, cols=None):
    return pd.read_stata(io.BytesIO(z.read(p)), convert_categoricals=False, columns=cols)


def to12(s):
    s = pd.Series(s).astype(str).str.replace(r"\.0$", "", regex=True)
    return pd.Series(np.where(s.str.len() == 11, s.str[:7] + s.str[7:9] + "0" + s.str[9:11], s), index=s.index)


v4 = pd.read_csv(f"{BASE}/charls_cesd_2011_2023_v4_solid.csv", dtype={"ID12": str})
ce = pd.read_csv(f"{BASE}/v4_cov_extra.csv", dtype={"ID12": str})
v4f = pd.read_csv(f"{BASE}/charls_cesd_2011_2023_v4_full.csv", dtype={"ID12": str})

# 1) person-level frame
p = ce[["ID12", "smoking_3cat", "alcohol_3cat", "bmi_cont", "comorb12_cat", "adl_iadl_any", "pce_log"]].copy()
bid = v4.drop_duplicates("ID12")[["ID12", "birthyear", "sex", "edu4", "urban", "province"]].copy()
p = p.merge(bid, on="ID12", how="left")
p["age2011"] = 2011 - pd.to_numeric(p["birthyear"], errors="coerce")
p["female"] = (pd.to_numeric(p["sex"], errors="coerce") == 2).astype(float)
north = ["北京", "天津", "河北", "山西", "内蒙古", "辽宁", "吉林", "黑龙江", "山东", "河南", "陕西", "甘肃", "青海", "宁夏", "新疆"]
p["north"] = p["province"].astype(str).apply(lambda s: int(any(k in s for k in north)))
p["province"] = p["province"].astype(str)
for c in ["edu4", "urban"]:
    p[c] = pd.to_numeric(p[c], errors="coerce")

# 2) baseline CES-D and solid (2011 record, from v4_full)
b11 = v4f[v4f["wave"] == 2011].drop_duplicates("ID12").set_index("ID12")
p["b_cesd"] = p["ID12"].map(b11["cesd"])
p["b_solid"] = p["ID12"].map(b11["solid_cook"])

# 3) auxiliaries: waist qm002; self-rated health 2011 (da001 / da080, alternate versions)
H = rd("CHARLS/CHARLS 第一波（2011）/health_status_and_functioning.dta", ["ID", "da001", "da080"])
H["ID12"] = to12(H["ID"])
for c in ["da001", "da080"]:
    H[c] = pd.to_numeric(H[c], errors="coerce")
    H.loc[~H[c].isin([1, 2, 3, 4, 5]), c] = np.nan
H["srh"] = H["da001"].fillna(H["da080"])
B = rd("CHARLS/CHARLS 第一波（2011）/biomarkers.dta", ["ID", "qm002"])
B["ID12"] = to12(B["ID"])
B["waist"] = pd.to_numeric(B["qm002"], errors="coerce")
B.loc[(B["waist"] < 40) | (B["waist"] > 200), "waist"] = np.nan
p = p.merge(H.drop_duplicates("ID12")[["ID12", "srh"]], on="ID12", how="left")
p = p.merge(B.drop_duplicates("ID12")[["ID12", "waist"]], on="ID12", how="left")

keep = ["ID12", "age2011", "female", "edu4", "urban", "north", "province",
        "b_cesd", "b_solid", "smoking_3cat", "alcohol_3cat", "bmi_cont", "comorb12_cat",
        "adl_iadl_any", "pce_log", "waist", "srh"]
p = p[keep].sort_values("ID12").reset_index(drop=True)
assert len(p) == 16515 and p["ID12"].is_unique
p.to_csv(f"{BASE}/s1_mice_input.csv", index=False)
print("saved s1_mice_input.csv", p.shape)
print(p.isna().mean().round(3).to_dict())
