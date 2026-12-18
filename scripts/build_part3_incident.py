# -*- coding: utf-8 -*-
"""Part 3：新发抑郁队列（2011 固定队列，基线 CES-D<10）—— 数据集构建"""
import os
import numpy as np
import pandas as pd

BASE = os.environ.get("CHARLS_BASE", ".")

f = pd.read_csv(f"{BASE}/charls_cesd_2011_2023_v4_full.csv", dtype={"ID12": str}).sort_values(["ID12", "wave"]).reset_index(drop=True)

# baseline: 2011, CES-D<10, solid_cook nonmissing
b = f[(f.wave == 2011) & (f.cesd < 10) & (f.solid_cook.notna())].copy()
print("baseline (CES-D<10 & solid_cook nonmissing):", len(b))
ids = set(b.ID12)

fu = f[(f.ID12.isin(ids)) & (f.wave > 2011)].copy()
obs = fu[fu.cesd.notna()].sort_values(["ID12", "wave"]).copy()
print("follow-up records total (all):", len(fu), "persons", fu.ID12.nunique())
print("observed CES-D records:", len(obs), "persons", obs.ID12.nunique())

ev = obs[obs.cesd >= 10].groupby("ID12")["wave"].first().rename("evwave")
obs = obs.merge(ev, on="ID12", how="left")
obs["is_event"] = (obs.wave == obs.evwave).astype(int)
obs = obs[obs.evwave.isna() | (obs.wave <= obs.evwave)].copy()
print("records until event:", len(obs), "persons", obs.ID12.nunique(), "events", int(obs.is_event.sum()))
print(obs.groupby("wave").agg(n=("ID12", "size"), ev=("is_event", "sum")).to_dict())

b2 = b.set_index("ID12")[["age", "sex", "edu4", "urban", "cesd", "solid_cook", "iyear", "imonth"]].rename(
    columns={"age": "b_age", "sex": "b_sex", "edu4": "b_edu4", "urban": "b_urban", "cesd": "b_cesd",
             "solid_cook": "b_solid", "iyear": "b_iyear", "imonth": "b_imonth"})
obs = obs.join(b2, on="ID12")
obs = obs.sort_values(["ID12", "wave"]).reset_index(drop=True)

obs["cur_ym"] = obs["iyear"] * 12 + obs["imonth"]
obs["prev_ym"] = obs.groupby("ID12")["cur_ym"].shift(1)
first_mask = obs.groupby("ID12").cumcount() == 0
obs.loc[first_mask, "prev_ym"] = (obs.loc[first_mask, "b_iyear"] * 12 + obs.loc[first_mask, "b_imonth"])
obs["dt"] = (obs["cur_ym"] - obs["prev_ym"]) / 12
print("dt describe:", obs.dt.describe().round(2).to_dict(), "neg:", int((obs.dt <= 0).sum()))

prevwave = {2: 2011, 3: 2013, 4: 2015, 5: 2018, 6: 2020}
wmap = {2011: 2, 2013: 3, 2015: 4, 2018: 5, 2020: 6, 2021: 7}
look = f.set_index(["ID12", "wave"])["solid_cook"].to_dict()
obs["lag_solid"] = [look.get((i, prevwave.get(wmap.get(w, 7), None)), np.nan) for i, w in zip(obs.ID12, obs.wave)]
# simpler: lagged exposure = solid_cook of previous wave in wave sequence
import numpy as np
arr_prev = []
for i, w in zip(obs.ID12, obs.wave):
    if w == 2013:
        arr_prev.append(look.get((i, 2011), np.nan))
    elif w == 2015:
        arr_prev.append(look.get((i, 2013), np.nan))
    elif w == 2018:
        arr_prev.append(look.get((i, 2015), np.nan))
    elif w == 2020:
        arr_prev.append(look.get((i, 2018), np.nan))
    elif w == 2021:
        arr_prev.append(look.get((i, 2020), np.nan))
obs["lag_solid"] = arr_prev
print("lag_solid missing:", int(obs.lag_solid.isna().sum()), "of", len(obs))

# v1 file (42 columns; no interval-start exposure)
assert obs.shape[1] == 42, obs.shape
obs.to_csv(f"{BASE}/charls_part3_incident_1.csv", index=False)
print("saved charls_part3_incident_1.csv", obs.shape, obs.ID12.nunique())

# ---- v2: interval-start exposure (lag_solid_obs) ----
obs["prev_solid_obs"] = obs.groupby("ID12")["solid_cook"].shift(1)
obs.loc[first_mask, "prev_solid_obs"] = obs.loc[first_mask, "b_solid"]
obs["lag_solid_obs"] = obs["prev_solid_obs"]
assert len(obs) == 24104, len(obs)
assert obs.shape[1] == 44, obs.shape
assert int(obs["lag_solid_obs"].isna().sum()) == 176, int(obs["lag_solid_obs"].isna().sum())
assert int(obs["lag_solid_obs"].notna().sum()) == 23928
assert int(obs.loc[obs["lag_solid_obs"].notna(), "is_event"].sum()) == 4078
obs.to_csv(f"{BASE}/charls_part3_incident_2.csv", index=False)
print("saved charls_part3_incident_2.csv", obs.shape, obs.ID12.nunique())
print("baseline persons:", len(ids), "with >=1 follow-up CESD:", obs.ID12.nunique())
print("no follow-up:", len(ids) - obs.ID12.nunique())
