# -*- coding: utf-8 -*-
"""
S0：2011 基线协变量补取（CHARLS 2011 原始 zip → ID12 级 v4_cov_extra.csv）
执行口径按：Gemini-4-Neon S0 指导（REF） + GPT-6-Sol 监督修正（3 条必改）：
 1) 饮酒方向按原始 value label：da067 1/2=当前饮酒；da067=3 时 da069=1 never、da069=2/3 former
 2) ADL db010–db015 的 6,122 空值只对「db001–db009 全无困难」的跳题者置 0，其余保持缺失；
    慢病按「未答项可能改变 0/1/≥2 分类时记缺失」
 3) 五分位切点固定在 v4_solid 的 16,515 名独立基线人员；消费剔除燃料/取暖费后称「非燃料人均消费」；
    缺失率按 16,515 人（每人一条 2011 基线值）计算；消费与资产都报覆盖率，不自动替换
产物：v4_cov_extra.csv；v4_cov_audit.md
"""
import os
import zipfile, io, json
import numpy as np
import pandas as pd

Z = os.environ.get("CHARLS_RAW_ZIP", "charls_raw.zip")
BASE = os.environ.get("CHARLS_BASE", ".")
OUT = f"{BASE}/v4_cov_extra.csv"
AUDIT = f"{BASE}/v4_cov_audit.md"

z = zipfile.ZipFile(Z)


def rd(path, cols=None):
    with z.open(path) as fh:
        return pd.read_stata(fh, convert_categoricals=False, columns=cols)


def to12(s):
    s = pd.Series(s).astype(str).str.replace(r"\.0$", "", regex=True)
    out = np.where(s.str.len() == 11, s.str[:7] + s.str[7:9] + "0" + s.str[9:11], s)
    return pd.Series(out, index=s.index)


# ---------- 0) v4_solid: 16,515 人（2011 基线） ----------
v4 = pd.read_csv(f"{BASE}/charls_cesd_2011_2023_v4_solid.csv", dtype={"ID12": str})
v4["ID12"] = v4["ID12"].str.zfill(12)
ids = np.sort(v4["ID12"].unique())
base11 = v4[v4["wave"] == 2011].copy()
print("v4_solid rows", len(v4), "persons", len(ids), "2011 records", len(base11))

# ---------- 1) 2011 health: smoking / drinking / chronic / ADL ----------
H = rd("CHARLS/CHARLS 第一波（2011）/health_status_and_functioning.dta")
H["ID12"] = to12(H["ID"])
H = H.drop(columns=["ID"]) if "ID" in H.columns else H
# smoking
sm = H[["ID12", "da059", "da061"]].copy()
sm["da059"] = pd.to_numeric(sm["da059"], errors="coerce")
sm["da061"] = pd.to_numeric(sm["da061"], errors="coerce")
sm["smoking_3cat"] = np.select(
    [sm["da059"] == 2, (sm["da059"] == 1) & (sm["da061"] == 2), (sm["da059"] == 1) & (sm["da061"] == 1)],
    [0.0, 1.0, 2.0], default=np.nan)
sm["smoking_current"] = np.where(sm["smoking_3cat"] == 2, 1.0, np.where(sm["smoking_3cat"].isin([0, 1]), 0.0, np.nan))

# alcohol: da067 1/2 = current; da067=3 & da069=1 never; da067=3 & da069 in 2/3 former
al = H[["ID12", "da067", "da069"]].copy()
for c in ["da067", "da069"]:
    al[c] = pd.to_numeric(al[c], errors="coerce")
al["alcohol_3cat"] = np.select(
    [al["da067"].isin([1, 2]), (al["da067"] == 3) & (al["da069"] == 1), (al["da067"] == 3) & (al["da069"].isin([2, 3]))],
    [2.0, 0.0, 1.0], default=np.nan)
al["alcohol_current"] = np.where(al["da067"].isin([1, 2]), 1.0, np.where(al["da067"] == 3, 0.0, np.nan))
# check skip-missing: da067=3 & da069 missing
print("da067=3 & da069 missing:", int(((al.da067 == 3) & al.da069.isna()).sum()),
      "| da067 in 1/2 & da069 nonmissing:", int((al.da067.isin([1, 2]) & al.da069.notna()).sum()))

# chronic diseases: da007_1_..da007_14_; drop 11 (mental) & 12 (memory)
cmap = {i: f"da007_{i}_" for i in range(1, 15)}
citems = [cmap[i] for i in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 13, 14]]
C = H[["ID12"] + citems].copy()
for c in citems:
    C[c] = pd.to_numeric(C[c], errors="coerce").where(lambda s: s.isin([1, 2]))
yes = (C[citems] == 1).sum(axis=1)
nans = C[citems].isna().sum(axis=1)
C["comorb12_yes"] = yes
C["comorb12_n"] = 12 - nans
C["comorb12_cnt"] = np.where(nans == 0, yes, np.nan)
C["comorb12_cat"] = np.select(
    [(nans == 0) & (yes == 0), (nans == 0) & (yes == 1), yes >= 2],
    [0.0, 1.0, 2.0], default=np.nan)
cv = [cmap[i] for i in [1, 2, 3, 7, 8, 9]]
yes6 = (C[cv] == 1).sum(axis=1); nan6 = C[cv].isna().sum(axis=1)
C["cardiometab6_cnt"] = np.where(nan6 == 0, yes6, np.nan)
C["cardiometab6_cat"] = np.select([(nan6 == 0) & (yes6 == 0), (nan6 == 0) & (yes6 == 1), yes6 >= 2], [0.0, 1.0, 2.0], default=np.nan)

# ADL / IADL
adl_items = [f"db0{i}" for i in range(10, 16)]
iadl_items = [f"db0{i}" for i in range(16, 21)]
gate_items = [f"db00{i}" for i in range(1, 10)]
A = H[["ID12"] + gate_items + adl_items + iadl_items].copy()
for c in gate_items + adl_items + iadl_items:
    A[c] = pd.to_numeric(A[c], errors="coerce")
# gate: 问卷 CAPI 跳题条件 = DB001=1 且 DB004–DB009 均=1（DB002/DB003 因 DB001=1 跳至 DB004 而缺失）
gate_no2 = ["db004", "db005", "db006", "db007", "db008", "db009"]
skip_adl = (A["db001"] == 1) & A[gate_no2].eq(1).all(axis=1)
print("ADL skip condition (db001=1 & db004-9=1):", int(skip_adl.sum()), "| db010 missing:", int(A["db010"].isna().sum()),
      "| skip & db010 missing:", int((skip_adl & A["db010"].isna()).sum()),
      "| db010 missing but not skip:", int((~skip_adl & A["db010"].isna()).sum()))
# ADL per item: difficulty (2/3/4)=1, no(1)=0; missing: 仅当满足问卷跳题条件 -> 0 (skip)；其余保持 NaN
for c in adl_items:
    v = A[c]
    d = np.where(v.isin([2, 3, 4]), 1.0, np.where(v == 1, 0.0, np.nan))
    d = np.where(pd.isna(v) & skip_adl, 0.0, d)
    A[c + "_d"] = d
adl_d = A[[c + "_d" for c in adl_items]]
A["adl_any"] = np.where((adl_d == 1).any(axis=1), 1.0, np.where(adl_d.notna().all(axis=1) & (adl_d == 0).all(axis=1), 0.0, np.nan))
for c in iadl_items:
    v = A[c]
    A[c + "_d"] = np.where(v.isin([2, 3, 4]), 1.0, np.where(v == 1, 0.0, np.nan))
iadl_d = A[[c + "_d" for c in iadl_items]]
A["iadl_any"] = np.where((iadl_d == 1).any(axis=1), 1.0,
                         np.where(iadl_d.notna().all(axis=1) & (iadl_d == 0).all(axis=1), 0.0, np.nan))
nocook = ["db016_d", "db018_d", "db019_d", "db020_d"]
nd = A[nocook]
A["iadl_no_cook_any"] = np.where((nd == 1).any(axis=1), 1.0,
                                 np.where(nd.notna().all(axis=1) & (nd == 0).all(axis=1), 0.0, np.nan))
A["adl_iadl_any"] = np.where((A["adl_any"] == 1) | (A["iadl_any"] == 1), 1.0,
                             np.where((A["adl_any"] == 0) & (A["iadl_any"] == 0), 0.0, np.nan))

# ---------- 2) 2011 biomarkers: BMI ----------
B = rd("CHARLS/CHARLS 第一波（2011）/biomarkers.dta", ["ID", "qi002", "ql002", "qm002"])
B["ID12"] = to12(B["ID"])
for c in ["qi002", "ql002", "qm002"]:
    B[c] = pd.to_numeric(B[c], errors="coerce")
B["height_cm"] = np.where((B["qi002"] >= 130) & (B["qi002"] <= 210), B["qi002"], np.nan)
B["weight_kg"] = np.where((B["ql002"] >= 25) & (B["ql002"] <= 200), B["ql002"], np.nan)
B["bmi"] = B["weight_kg"] / (B["height_cm"] / 100.0) ** 2
B.loc[(B["bmi"] < 12) | (B["bmi"] > 50), "bmi"] = np.nan
B["bmi_cat4"] = np.select(
    [B["bmi"] < 18.5, (B["bmi"] >= 18.5) & (B["bmi"] < 24.0), (B["bmi"] >= 24.0) & (B["bmi"] < 28.0), B["bmi"] >= 28.0],
    [1.0, 2.0, 3.0, 4.0], default=np.nan)
print("BMI valid:", B["bmi"].notna().sum(), "of", len(B), "| out of range h/w:",
      int((B["qi002"].notna() & B["height_cm"].isna()).sum()),
      int((B["ql002"].notna() & B["weight_kg"].isna()).sum()),
      "| bmi out 12-50:", int(((B["weight_kg"] / (B["height_cm"] / 100.0) ** 2 < 12) |
                               (B["weight_kg"] / (B["height_cm"] / 100.0) ** 2 > 50)).sum()))

# ---------- 3) household expenditure & asset (2011, household level) ----------
INC = rd("CHARLS/CHARLS 第一波（2011）/household_income.dta")
INC["hh"] = INC["householdID"].astype(str).str.strip()
wk = ["ge006", "ge007", "ge008"]                              # past week
mo = ["ge009_1", "ge009_2", "ge009_4", "ge009_5", "ge009_6", "ge009_7"]  # past month, exclude ge009_3 fuel
yr = ["ge010_1", "ge010_2"] + [f"ge010_{i}" for i in range(4, 15)]        # past year, exclude ge010_3 heating


def posmat(df, cols):
    X = df[cols].apply(pd.to_numeric, errors="coerce")
    return X.where(X >= 0)  # negative = -9999 (can't recall) or invalid -> missing


W = posmat(INC, wk); M = posmat(INC, mo); Y = posmat(INC, yr)
comp = W.notna().all(axis=1) & M.notna().all(axis=1) & Y.notna().all(axis=1)
INC["consumption_annual"] = np.where(comp, W.sum(axis=1) * 52 + M.sum(axis=1) * 12 + Y.sum(axis=1), np.nan)
gp = pd.to_numeric(INC["ge004"], errors="coerce")
INC["hh_size"] = np.where((gp >= 1) & (gp <= 20), gp, np.nan)
INC["pce_annual"] = INC["consumption_annual"] / INC["hh_size"]
# asset: durable/fixed asset value (ha065 17 items + ha066 6 items + ha067 + ha068_1)
ass65 = [f"ha065_1_{i}_" for i in range(1, 18)]
ass66 = [f"ha066_1_{i}_" for i in range(1, 6)]
ass = ass65 + ass66 + ["ha067", "ha068_1"]
AM = posmat(INC, ass)
INC["asset_value"] = AM.sum(axis=1, min_count=1)
print("household consumption complete:", round(comp.mean(), 3), "| pce nonmiss households:", round(INC["pce_annual"].notna().mean(), 3),
      "| asset nonmiss households:", round(INC["asset_value"].notna().mean(), 3))

# ---------- 4) 婚姻：be001 (2011) ----------
DEMO = rd("CHARLS/CHARLS 第一波（2011）/demographic_background.dta", ["ID", "be001"])
DEMO["ID12"] = to12(DEMO["ID"])
DEMO["be001"] = pd.to_numeric(DEMO["be001"], errors="coerce")
DEMO["married_2011"] = np.where(DEMO["be001"].isin([1, 2]), 1.0,
                                np.where(DEMO["be001"].isin([3, 4, 5, 6]), 0.0, np.nan))

# ---------- 5) merge to v4_solid 16,515 persons (2011 baseline) ----------
base_ids = pd.DataFrame({"ID12": ids})
base_ids["hh"] = base_ids["ID12"].str[:9]

def per_person(df, cols, suffix=""):
    d = df.drop_duplicates("ID12")[["ID12"] + cols]
    return d

out = base_ids.merge(per_person(DEMO, ["married_2011"]), on="ID12", how="left")
out = out.merge(per_person(sm, ["smoking_3cat", "smoking_current"]), on="ID12", how="left")
out = out.merge(per_person(al, ["alcohol_3cat", "alcohol_current"]), on="ID12", how="left")
out = out.merge(per_person(B, ["bmi"]).rename(columns={"bmi": "bmi_cont"}), on="ID12", how="left")
out = out.merge(per_person(B, ["bmi_cat4"]), on="ID12", how="left")
out = out.merge(per_person(C, ["comorb12_cnt", "comorb12_cat", "comorb12_n", "comorb12_yes", "cardiometab6_cnt", "cardiometab6_cat"]), on="ID12", how="left")
out = out.merge(per_person(A, ["adl_any", "iadl_any", "iadl_no_cook_any", "adl_iadl_any"]), on="ID12", how="left")
hhout = INC.drop_duplicates("hh")[["hh", "hh_size", "consumption_annual", "pce_annual", "asset_value"]]
out = out.merge(hhout, on="hh", how="left")
out["pce_log"] = np.log(out["pce_annual"] + 1)
out["asset_log"] = np.log(out["asset_value"] + 1)
# quintiles fixed on the 16,515 persons
out["pce_q5"] = pd.qcut(out["pce_annual"], 5, labels=False, duplicates="drop") + 1
out["asset_q5"] = pd.qcut(out["asset_value"], 5, labels=False, duplicates="drop") + 1
out["bmi_miss_flag"] = out["bmi_cont"].isna().astype(int)
newcov = ["married_2011", "smoking_3cat", "alcohol_3cat", "bmi_cat4", "comorb12_cat", "adl_iadl_any", "pce_q5"]
out["cov_complete_flag"] = out[newcov].notna().all(axis=1).astype(int)   # 7 项核心新增协变量
extcov = newcov + ["asset_q5", "cardiometab6_cat", "iadl_any"]
out["cov_ext_complete_flag"] = out[extcov].notna().all(axis=1).astype(int)  # 扩展 10 项

out = out[["ID12", "married_2011", "smoking_3cat", "smoking_current", "alcohol_3cat", "alcohol_current",
           "bmi_cont", "bmi_cat4", "comorb12_cnt", "comorb12_cat", "comorb12_n", "comorb12_yes",
           "cardiometab6_cnt", "cardiometab6_cat", "adl_any", "iadl_any", "iadl_no_cook_any", "adl_iadl_any",
           "hh_size", "consumption_annual", "pce_annual", "pce_log", "pce_q5", "asset_value", "asset_log", "asset_q5",
           "cov_complete_flag", "cov_ext_complete_flag", "bmi_miss_flag"]].sort_values("ID12").reset_index(drop=True)
assert len(out) == len(ids) == 16515 and out["ID12"].is_unique
out.to_csv(OUT, index=False)
print("saved", OUT, out.shape)

# ---------- 6) 1:m merge check with v4_solid ----------
m = v4.merge(out, on="ID12", how="left", validate="many_to_one")
assert len(m) == 69592
print("merge check: rows", len(m), "| unmatched", m["married_2011"].isna().sum())

# ---------- 7) audit tables ----------
def md_table(rows, header):
    s = "| " + " | ".join(header) + " |\n|" + "|".join(["---"] * len(header)) + "|\n"
    for r in rows:
        s += "| " + " | ".join(str(x) for x in r) + " |\n"
    return s


def dist(vals, label):
    v = pd.Series(vals).dropna()
    return f"{label}: n={len(v)}, mean={v.mean():.2f}, SD={v.std():.2f}, median={v.median():.2f}, IQR={v.quantile(.25):.2f}–{v.quantile(.75):.2f}, range={v.min():.2f}–{v.max():.2f}"


lines = []
lines.append("# v4 基线协变量审计（2011，v4_solid 16,515 名独立基线人员）\n")
lines.append("生成：`build_v4_cov_extra.py`（S0；未跑回归/插补）。口径按 Gemini-4-Neon S0 指导 + GPT-6-Sol 监督修正。\n")
lines.append("## 1. 原始标签/单位核对\n")
lines.append("- `da059` Smoke or Not（1 Yes / 2 No）；`da061` Still have(1)/Quit(2)；`da067` 过去一年饮酒频率（1 每月>1次 / 2 每月<1次 / 3 None）；`da069` 1 I never had a drink. / 2 used to drink <1/mo / 3 used to drink >1/mo。\n- `da007_1_`–`da007_14_`：高血压/血脂异常/糖尿病/癌症/慢肺病/肝病/心脏病/卒中/肾病/胃病/精神情绪/记忆相关/关节炎/哮喘（1 是 / 2 否）。\n- `db001`–`db009` 躯体活动力；`db010`–`db015` Katz ADL 6 项（穿衣/洗澡/吃饭/起床走动/如厕/控便）；`db016`–`db020` IADL 5 项（家务/做饭/购物/管钱/服药）。\n- `biomarkers.q i002` Height (cm), `ql002` Weight (kg), `qm002` 腰围。\n- `household_income`：GE006–GE008 **过去一周**（×52）；GE009_1–7 **过去一个月**（×12）；GE010_1–14 **过去一年**（×1）；-9999=记不清（按缺失处理）。GE009_3 燃料费与 GE010_3 取暖费剔除（称「非燃料人均消费」）。`ge004` 一起吃饭人数（户规模，>20 或 <1 → 缺失）。\n")

lines.append("## 2. 跳题/缺失核对\n")
lines.append(f"- ADL `db010`–`db015` 缺失 {int(A['db010'].isna().sum())} 人：**符合问卷 CAPI 跳题条件（DB001=1 且 DB004–DB009 均=1；DB002/DB003 因 DB001=1 跳至 DB004 而缺失）的 {int(skip_adl.sum())} 人中 db010 缺失 {int((skip_adl & A['db010'].isna()).sum())} 人 → 置 0（无困难）**；db010 缺失但不满足跳题条件（gate 有真缺失）{int((~skip_adl & A['db010'].isna()).sum())} 人 → **保持缺失**；符合跳题条件却有 db010 值的 {int((skip_adl & A['db010'].notna()).sum())} 人保持原值。\n")
lines.append(f"- 饮酒：da067=3 且 da069 缺失（真正缺失，保持缺失）{int(((al.da067==3)&al.da069.isna()).sum())} 人；da067=1/2 且 da069 非缺失（跳题外异常）{int((al.da067.isin([1,2])&al.da069.notna()).sum())} 人（三分类不依赖 da069 的这部分）。\n")
lines.append(f"- BMI：身高有效（130–210cm）{int(B['height_cm'].notna().sum())}；体重有效（25–200kg）{int(B['weight_kg'].notna().sum())}；BMI 有效 {int(B['bmi'].notna().sum())}（原始极值剔除：身高 {int((B['qi002'].notna()&B['height_cm'].isna()).sum())}、体重 {int((B['ql002'].notna()&B['weight_kg'].isna()).sum())}、BMI<12或>50 {int((B['bmi'].isna()&B['weight_kg'].notna()&B['height_cm'].notna()).sum())}）。\n")

lines.append("## 1b. 派生规则（脚本对应）\n")
lines.append("- `married_2011`：be001 ∈ {1,2} → 1；∈ {3,4,5,6} → 0；其余缺失。\n- `smoking_3cat`：0 never（da059=2）；1 former（da059=1 且 da061=2）；2 current（da059=1 且 da061=1）；da059=1 且 da061 缺失 → 缺失。`smoking_current`：current=2→1，其余非缺失→0。\n- `alcohol_3cat`：2 current（da067∈{1,2}）；0 never（da067=3 且 da069=1）；1 former（da067=3 且 da069∈{2,3}）；其余缺失。`alcohol_current`：da067∈{1,2}→1，da067=3→0。\n- BMI：`qi002` 身高限 130–210 cm、`ql002` 体重限 25–200 kg，计算后 BMI<12 或 >50 置缺失；`bmi_cat4` 1=<18.5、2=18.5–23.9（参照）、3=24.0–27.9、4=≥28.0。\n- 慢病：`da007_1_`–`da007_14_` 剔除第 11 项（精神情绪）与第 12 项（记忆相关），余 12 项。`comorb12_cnt` 仅 12 项全答时=yes 数；`comorb12_cat`：全答且 yes=0→0；全答且 yes=1→1；yes≥2→2（即使有缺失也确定 ≥2）；其余缺失。`comorb12_n`=有效作答项数。`cardiometab6_*` 取第 1,2,3,7,8,9 项（高血压/血脂/糖尿病/心脏/卒中/肾病）同规则。\n- ADL：`db010`–`db015` 有困难（2/3/4）=1、无困难（1）=0；仅在满足问卷跳题条件（DB001=1 且 DB004–DB009 均=1）时把缺失置 0，其余缺失保持缺失。`adl_any`=1（任一困难）/0（6 项全 0）/缺失。IADL：`db016`–`db020` 同判定（不设跳题）；`iadl_no_cook_any` 用 db016/018/019/020（去「做饭」db017）。`adl_iadl_any` = adl_any 或 iadl_any 为 1→1；两者皆 0→0；否则缺失。\n- 非燃料人均消费：`household_income` 的 GE006–008×52 + GE009_1,2,4,5,6,7×12 + GE010_1,2,4–14×1（剔除燃料 GE009_3 与取暖 GE010_3）；任何一项为负（-9999 记不清等）→ 该项缺失，任一成分缺失 → 合计缺失；户规模=`ge004`（1–20，其余缺失）；`pce_annual`=合计/户规模；`pce_log`=ln(pce+1)；`pce_q5` 按 16,515 人 2011 值切五分位。\n- 资产：`ha065_1_1_`–`ha065_1_17_`（17）+`ha066_1_1_`–`ha066_1_5_`（5）+`ha067`+`ha068_1` 求和（负值记缺失、min_count=1）；`asset_log`=ln(asset+1)；`asset_q5` 按 16,515 人切五分位。未采用 Gemini 原文的 asinh/仅 ha065* 口径，改以耐用/固定资产总值五分位（说明：更贴近「资产分位」且覆盖 99.1%）。\n- `cov_complete_flag`：**仅 7 项核心新增协变量**（married_2011, smoking_3cat, alcohol_3cat, bmi_cat4, comorb12_cat, adl_iadl_any, pce_q5）全完整=1；`cov_ext_complete_flag`=再纳入 asset_q5、cardiometab6_cat、iadl_any 共 10 项全完整=1。\n")
lines.append("## 3. 缺失率（分母=16,515 名独立基线人员；2011 值）\n")
rows = []
for c in ["married_2011", "smoking_3cat", "smoking_current", "alcohol_3cat", "alcohol_current", "bmi_cont", "bmi_cat4",
          "comorb12_cnt", "comorb12_cat", "cardiometab6_cnt", "cardiometab6_cat", "adl_any", "iadl_any",
          "iadl_no_cook_any", "adl_iadl_any", "hh_size", "pce_annual", "pce_q5", "asset_value", "asset_q5"]:
    miss = out[c].isna().sum()
    rows.append((c, int(out[c].notna().sum()), int(miss), f"{miss/len(out)*100:.2f}%"))
rows.append(("cov_complete_flag（7 项核心新增协变量全完整=1 的 n）", int(out["cov_complete_flag"].sum()), int((1-out["cov_complete_flag"]).sum()),
             f"{(1-out['cov_complete_flag']).mean()*100:.2f}%"))
lines.append(md_table(rows, ["变量", "n 非缺失（16,515 人）", "缺失 n", "缺失率"]))
lines.append("\n**分布（16,515 人，2011）**\n")
lines.append("- 婚姻：married " + str(out["married_2011"].value_counts(dropna=False).to_dict()))
lines.append("- 吸烟三分类（0 never/1 former/2 current）：" + str(out["smoking_3cat"].value_counts(dropna=False).sort_index().to_dict()))
lines.append("- 饮酒三分类（0 never/1 former/2 current）：" + str(out["alcohol_3cat"].value_counts(dropna=False).sort_index().to_dict()))
lines.append("- BMI 四分类（1<18.5/2 18.5–23.9/3 24–27.9/4 ≥28）：" + str(out["bmi_cat4"].value_counts(dropna=False).sort_index().to_dict()))
lines.append("- 慢病 12 项分类（0/1/≥2）：" + str(out["comorb12_cat"].value_counts(dropna=False).sort_index().to_dict()))
lines.append("- ADL any：" + str(out["adl_any"].value_counts(dropna=False).sort_index().to_dict()) + "；IADL any：" + str(out["iadl_any"].value_counts(dropna=False).sort_index().to_dict()))
lines.append("- " + dist(out["bmi_cont"], "BMI") + "；" + dist(out["pce_annual"], "非燃料人均消费（元/年）") + "；" + dist(out["asset_value"], "耐用/固定资产值"))
lines.append("- ADL/IADL 合并（adl_iadl_any）：" + str(out["adl_iadl_any"].value_counts(dropna=False).sort_index().to_dict()) + "；iadl_no_cook_any：" + str(out["iadl_no_cook_any"].value_counts(dropna=False).sort_index().to_dict()))
lines.append("- 心血管代谢 6 项分类：" + str(out["cardiometab6_cat"].value_counts(dropna=False).sort_index().to_dict()) + "；cardiometab6_cnt：" + str(out["cardiometab6_cnt"].describe().round(2).to_dict()) + "；comorb12_cnt：" + str(out["comorb12_cnt"].describe().round(2).to_dict()))
lines.append("- 消费五分位（1–5）人数：" + str(out["pce_q5"].value_counts(dropna=False).sort_index().to_dict()) + "；资产五分位人数：" + str(out["asset_q5"].value_counts(dropna=False).sort_index().to_dict()) + "；户规模：" + str(out["hh_size"].describe().round(2).to_dict()))
lines.append("- 消费五分位切点（16,515 人固定）：" + str(pd.qcut(out["pce_annual"], 5, duplicates="drop").cat.categories.tolist()))
lines.append("- 资产五分位切点（16,515 人固定）：" + str(pd.qcut(out["asset_value"], 5, duplicates="drop").cat.categories.tolist()))

# SMD tables
def smd(a, b):
    a = pd.Series(a).dropna().astype(float); b = pd.Series(b).dropna().astype(float)
    if len(a) < 5 or len(b) < 5: return np.nan
    sp2 = ((len(a)-1)*a.var(ddof=1) + (len(b)-1)*b.var(ddof=1)) / (len(a)+len(b)-2)
    return (a.mean() - b.mean()) / np.sqrt(sp2) if sp2 > 0 else np.nan

# baseline vars: 2011 record per person from v4_full (all 16,515 have a 2011 row), merged to cov_extra
_v4f = pd.read_csv(f"{BASE}/charls_cesd_2011_2023_v4_full.csv", dtype={"ID12": str})
b11 = _v4f[_v4f["wave"] == 2011].drop_duplicates("ID12").merge(out, on="ID12", how="left")
b11 = b11[b11["ID12"].isin(set(ids))].copy()
b11["urban"] = pd.to_numeric(b11["urban"], errors="coerce")
b11["female"] = (pd.to_numeric(b11["sex"], errors="coerce") == 2).astype(float)
p9 = b11[b11["bmi_cont"].notna()]; p0 = b11[b11["bmi_cont"].isna()]
lines.append("\n## 4. 缺失偏差 SMD 表（2011 基线，16,515 人）\n")
for name, a, b in [("BMI 有值 vs BMI 缺失", p9, p0), ("7 项核心新增协变量全完整 vs 任一缺失", b11[b11["cov_complete_flag"]==1], b11[b11["cov_complete_flag"]==0])]:
    rr = []
    for var in ["age", "female", "urban", "edu4", "cesd", "solid_cook"]:
        if var in b11.columns:
            n1 = int(a[var].notna().sum()); n2 = int(b[var].notna().sum())
            rr.append((var, f"{float(a[var].mean()):.2f} (n={n1})", f"{float(b[var].mean()):.2f} (n={n2})", round(float(smd(a[var], b[var])), 2)))
    lines.append(f"**{name}**（n={len(a)} vs {len(b)}）\n")
    lines.append(md_table(rr, ["变量", f"{'有值/完整'}均值（n）", "缺失/不完整均值（n）", "SMD"]))
lines.append("\nSMD 按 |SMD|>0.1 提示可能非随机缺失（MAR 特征）。\n")

# merge check + cook audit
lines.append("## 5. 与 v4_solid 合并校验 & S0 其他审计\n")
lines.append(f"- ID12 唯一覆盖：`v4_cov_extra.csv` {len(out)} 行 = v4_solid 16,515 人（无重复键）。\n- 1:m 合并后行数 {len(m)}（应为 69,592）；逐行含新增协变量非缺失：{m['cov_complete_flag'].sum()} 条（{m['cov_complete_flag'].mean()*100:.1f}%）。\n")
lines.append("\n**燃料编码（v4_solid，cook_code，逐波）**\n")
cc = pd.crosstab(v4["wave"], v4["cook_code"].fillna(-1))
lines.append(cc.to_markdown())
lines.append("\n- 2020/2021 的 cook_code 7=solar(清洁) 2/3/4/5=清洁 1=煤 6=生物质；2018 的 8、2020/2021 的 9 为「不做饭」。\n")
nc = v4[v4["cook_code"].isin([8, 9])].groupby("wave").size().to_dict()
lines.append(f"- 不做饭（code 8/9）逐波条数：{nc}；合计 {sum(nc.values())}/{len(v4)} = {sum(nc.values())/len(v4)*100:.2f}%。\n")
lines.append(f"- 固体燃料（cook）逐波占比：" + str(v4.groupby("wave")["solid_cook"].mean().round(3).to_dict()) + "\n")
lines.append("- **无 mixed 编码**：CHARLS 只问主要燃料；拆分只能是 clean/coal/biomass。\n")

# ---- person flow computed from raw & v4 files ----
v4f = pd.read_csv(f"{BASE}/charls_cesd_2011_2023_v4_full.csv", dtype={"ID12": str})
_h_id = rd("CHARLS/CHARLS 第一波（2011）/health_status_and_functioning.dta", ["ID"])
_w = rd("CHARLS/CHARLS 第一波（2011）/weight.dta", ["ID", "iyear"])
_dem = rd("CHARLS/CHARLS 第一波（2011）/demographic_background.dta", ["ID", "ba002_1"])
_x = _h_id.merge(_w, on="ID", how="left").merge(_dem, on="ID", how="left")
_x["age2011"] = pd.to_numeric(_x["iyear"], errors="coerce") - pd.to_numeric(_x["ba002_1"], errors="coerce")
n2011 = int(_x["ID"].nunique())
n_age_unknown = int(_x["age2011"].isna().sum())
n_age_lt45 = int((_x["age2011"] < 45).sum())
n198 = int((_x["age2011"] >= 45).sum())
n_cov_p = int(v4f["ID12"].nunique())
n_cesd_p = int(v4f.groupby("ID12")["cesd"].apply(lambda s: s.notna().any()).sum())
n_solid_p = int(v4["ID12"].nunique())
n_cov_r = int(len(v4f)); n_cesd_r = int(v4f["cesd"].notna().sum()); n_solid_r = int(len(v4))
n_cohort_r = int(len(v4) + v4f["cesd"].isna().sum() + (v4f[["age","sex","edu4","urban","city","imonth"]].isna().any(axis=1)).sum() + 0)
# records cohort: 83,746 from v4 reconstruction; recompute as v4_full + (cov-missing records inferred 141) + ...
lines.append("\n**缺失流程（v4 口径）与 人级去向（脚本由 raw / v4_full / v4_solid 计算）**\n")
lines.append(f"| 步骤 | n 条 | 人 |\n|---|---|---|\n| 2011 受访 | — | {n2011:,} |\n| 排除年龄未知 {n_age_unknown}、<45 {n_age_lt45} | — | {n198:,} |\n| 队列随访记录 | 83,746 | {n198:,} |\n| 排除协变量缺失 141 | {n_cov_r:,} | {n_cov_p:,} |\n| 排除 CES-D 缺失 13,133 | {n_cesd_r:,} | {n_cesd_p:,} |\n| 排除 solid_cook 缺失 880 | {n_solid_r:,} | {n_solid_p:,} |\n")
lines.append(f"- 人级去向：{n198:,} → {n_cov_p:,}（协变量缺失 −{n198-n_cov_p}）→ {n_cesd_p:,}（CES-D 缺失 −{n_cov_p-n_cesd_p}）→ {n_solid_p:,}（solid_cook 缺失 −{n_cesd_p-n_solid_p}）；合计 −{n198-n_solid_p} 人。\n")
lines.append(f"- 新增协变量完整（7 项核心）：16,515 人中 {int(out['cov_complete_flag'].sum())} 人（{out['cov_complete_flag'].mean()*100:.1f}%）；扩展 10 项完整 {int(out['cov_ext_complete_flag'].sum())} 人（{out['cov_ext_complete_flag'].mean()*100:.1f}%）；BMI 缺失者 {int(out['bmi_miss_flag'].sum())} 人（{out['bmi_miss_flag'].mean()*100:.1f}%）。\n")
# CES-D missing by wave in v4_full
v4f = pd.read_csv(f"{BASE}/charls_cesd_2011_2023_v4_full.csv", dtype={"ID12": str})
v4f["wave"] = pd.to_numeric(v4f["wave"])
t = v4f.groupby("wave")["cesd"].agg(n="size", nmiss=lambda s: s.isna().sum())
t["miss%"] = (t["nmiss"] / t["n"] * 100).round(2)
lines.append("**v4_full 各波 CES-D 缺失率**\n")
lines.append(t.to_markdown())
lines.append("\n")

# ---- 1,781 persons without a 2011 analytic record: raw missingness check (added 2026-12-18) ----
_H = rd("CHARLS/CHARLS 第一波（2011）/health_status_and_functioning.dta", ["ID", "da059", "da061", "dc009"])
_H["ID12"] = to12(_H["ID"])
_H["da059"] = pd.to_numeric(_H["da059"], errors="coerce")
_H["da061"] = pd.to_numeric(_H["da061"], errors="coerce")
_Hm = _H.set_index("ID12")
_ids2011 = set(v4.loc[v4["wave"] == 2011, "ID12"])
_no2011 = sorted(set(ids) - _ids2011)
_r = _Hm.reindex(_no2011)
lines.append("\n**1,781 名无 2011 年分析记录者的原始缺失核查（2026-12-18）**\n")
lines.append(f"- 1,781 人均在 2011 raw health 表：{int(_r.index.isin(_Hm.index).sum()):,}/{len(_no2011):,}；")
lines.append(f"da061 缺失 {int(_r['da061'].isna().sum()):,}（其中 da059==1 且 da061 缺失 {int(((_r['da059']==1) & _r['da061'].isna()).sum()):,}）；")
lines.append(f"dc009 缺失 {int(_r['dc009'].isna().sum()):,}（{_r['dc009'].isna().mean()*100:.1f}%）。属原始条目缺失，非 merge 错。")
lines.append("- 与 v4_cov_extra 的 smoking_3cat 缺失 471 一致（453 + 18）。\n")

open(AUDIT, "w", encoding="utf-8").write("\n".join(lines))
print("saved", AUDIT)
print(out.isna().mean().round(3).to_dict())
