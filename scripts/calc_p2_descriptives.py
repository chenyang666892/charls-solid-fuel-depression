# -*- coding: utf-8 -*-
"""P2 descriptive checks: follow-up span, geographic coverage, CES-D>=10 counts, and missing-CES-D comparison."""
import os
import json, numpy as np, pandas as pd
BASE = os.environ.get("CHARLS_BASE", ".")
inc = pd.read_csv(f"{BASE}/charls_cesd_2011_2023_v4_solid.csv",
                  usecols=["ID12","wave","iyear","imonth","age","sex","urban","edu4","solid_cook","cesd","cesd_ge10","city","province"])
full = pd.read_csv(f"{BASE}/charls_cesd_2011_2023_v4_full.csv",
                   usecols=["ID12","wave","cesd","age","sex","urban","edu4","solid_cook"])
inc["t"] = inc.iyear + (inc.imonth - 0.5) / 12
g = inc.groupby("ID12")["t"].agg(["min","max","count"])
g["span"] = g["max"] - g["min"]
def smd(a, b):
    a = pd.Series(a).dropna().astype(float); b = pd.Series(b).dropna().astype(float)
    sp = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    return float((a.mean() - b.mean()) / sp)
mis = full[full.cesd.isna()]
def desc(df):
    ok = df.solid_cook.notna()
    return {
        "records": int(len(df)), "participants": int(df.ID12.nunique()),
        "age_mean": round(float(df.age.mean()), 1), "age_sd": round(float(df.age.std(ddof=1)), 1),
        "female_n": int((df.sex == 2).sum()), "female_pct": round(float((df.sex == 2).mean()*100), 1),
        "urban_n": int(df.urban.sum()), "urban_pct": round(float(df.urban.mean()*100), 1),
        "illiterate_n": int((df.edu4 == 1).sum()), "illiterate_pct": round(float((df.edu4 == 1).mean()*100), 1),
        "edu_n": {str(int(k)): int(v) for k, v in df.edu4.value_counts().sort_index().items()},
        "solid_n_known": int((df.loc[ok, "solid_cook"] == 1).sum()), "solid_denom": int(ok.sum()),
        "solid_pct": round(float((df.loc[ok, "solid_cook"] == 1).mean()*100), 1),
    }
out = {
    "n_records": int(len(inc)), "n_participants": int(inc.ID12.nunique()),
    "cities": int(inc.city.nunique()), "provinces": int(inc.province.nunique()),
    "followup": {
        "definition": "first included interview month to last included interview month (per participant)",
        "median_years": round(float(g.span.median()), 1),
        "iqr": [round(float(g.span.quantile(.25)), 1), round(float(g.span.quantile(.75)), 1)],
        "total_person_years": int(round(float(g.span.sum()))),
        "mean_years": round(float(g.span.mean()), 2),
        "waves_mean": round(float(g["count"].mean()), 2),
    },
    "cesd_ge10": {"records_n": int(inc.cesd_ge10.sum()), "records_pct": round(float(inc.cesd_ge10.mean()*100), 1),
                  "participants_n": int(inc.groupby("ID12").cesd_ge10.max().sum()),
                  "participants_pct": round(float(inc.groupby("ID12").cesd_ge10.max().mean()*100), 1)},
    "missing_cesd": {
        "excluded": desc(mis), "included": desc(inc),
        "smd": {"age": round(smd(mis.age, inc.age), 2),
                "female": round(smd((mis.sex==2).astype(float), (inc.sex==2).astype(float)), 2),
                "urban": round(smd(mis.urban, inc.urban), 2),
                "illiterate": round(smd((mis.edu4==1).astype(float), (inc.edu4==1).astype(float)), 2),
                "solid": round(smd(mis.solid_cook, inc.solid_cook), 2)},
        "participants_overlap_included": int(len(set(mis.ID12) & set(inc.ID12))),
        "after_missing_cesd_records": int(len(full) - len(mis)),
        "fuel_excluded_after_cesd": int((len(full) - len(mis)) - len(inc)),
    },
}
json.dump(out, open(f"{BASE}/p2_descriptives.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False, indent=1))
