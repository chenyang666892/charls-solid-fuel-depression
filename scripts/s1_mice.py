# -*- coding: utf-8 -*-
"""S1 MICE（Python 链式方程，m=20，maxit=10）：
- 个体级 16,515 人（2011 基线）插补一次，再合并回 69,592 条
- 只插补：smoking_3cat, alcohol_3cat, bmi_cont, comorb12_cat, adl_iadl_any, pce_log
  （辅助变量 b_cesd, b_solid, waist, srh 也在插补循环内更新，但不用于分析）
- 预测因子：age2011, female, edu4 dummies, urban, north, province dummies + 其余全部变量
- 连续：BayesianRidge + 后验预测抽样（均值 + N(0, sigma)）
- 二分类：LogisticRegression → 取预测概率 → Bernoulli 抽样（不直接取整）
- 三分类：多项 LogisticRegression → 取预测概率 → 按概率抽样
- 不使用随访结局均值（GPT 监督：base scheme 仅基线）
用法：python3 s1_mice.py [m] [maxit]
输出：s1_mice_imputed.csv（long: ID12, imputation, 6 列）
"""
import os
import sys, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from sklearn.linear_model import BayesianRidge, LogisticRegression
from sklearn.preprocessing import StandardScaler

BASE = os.environ.get("CHARLS_BASE", ".")
M = int(sys.argv[1]) if len(sys.argv) > 1 else 20
MAXIT = int(sys.argv[2]) if len(sys.argv) > 2 else 10
SEED = 20261217

d0 = pd.read_csv(f"{BASE}/s1_mice_input.csv", dtype={"ID12": str})
d0["province"] = d0["province"].astype(str)
prov = pd.get_dummies(d0["province"], prefix="prov", drop_first=True, dtype=float)
edu = pd.get_dummies(d0["edu4"].astype(int), prefix="edu", drop_first=True, dtype=float)
STATIC = pd.concat([d0[["age2011", "female", "urban"]].astype(float), edu, prov], axis=1)  # north 与 province 共线，不重复放入
STATIC = STATIC.dropna(axis=1)
dummies = STATIC.columns.tolist()

TARGETS = ["smoking_3cat", "alcohol_3cat", "bmi_cont", "comorb12_cat", "adl_iadl_any", "pce_log"]
AUX = ["b_cesd", "b_solid", "waist", "srh"]
VARS = TARGETS + AUX
KIND = {"smoking_3cat": "cat3", "alcohol_3cat": "cat3", "comorb12_cat": "cat3", "adl_iadl_any": "bin",
        "b_solid": "bin", "bmi_cont": "cont", "pce_log": "cont", "b_cesd": "cont", "waist": "cont", "srh": "cont"}
CATS = {"smoking_3cat": [0, 1, 2], "alcohol_3cat": [0, 1, 2], "comorb12_cat": [0, 1, 2]}
d0["b_solid"] = pd.to_numeric(d0["b_solid"], errors="coerce")


def init_draw(rng, x):
    x = x.copy()
    obs = x.dropna().values
    miss = x.isna().values
    x.loc[miss] = rng.choice(obs, size=miss.sum(), replace=True)
    return x.astype(float)


def design(cur, var):
    cols = [cur[c].astype(float) for c in VARS if c != var]
    X = pd.concat(cols + [STATIC.reset_index(drop=True)], axis=1)
    return X.values


def sample_cat(prob, cats, rng):
    cdf = np.cumsum(prob, axis=1)
    cdf[:, -1] = 1.0
    u = rng.random(len(prob))[:, None]
    return np.array(cats)[(u > cdf).sum(axis=1)]


def run_chain(seed):
    rng = np.random.default_rng(seed)
    cur = d0[VARS].copy()
    for v in VARS:
        if cur[v].isna().any():
            cur[v] = init_draw(rng, cur[v])
    for it in range(MAXIT):
        for v in VARS:
            y = d0[v].astype(float)
            miss = y.isna().values
            if not miss.any():
                continue
            X = design(cur, v)
            obs = ~miss
            kind = KIND[v]
            if kind == "cont":
                mdl = BayesianRidge()
                mdl.fit(X[obs], y.values[obs])
                mu, sigma = mdl.predict(X[miss], return_std=True)
                cur.loc[miss, v] = np.maximum(mu + rng.normal(0, sigma), 0)
            elif kind == "bin":
                sc = StandardScaler().fit(X[obs])
                mdl = LogisticRegression(max_iter=500, C=1.0, solver="lbfgs")
                mdl.fit(sc.transform(X[obs]), y.values[obs].astype(int))
                pr = mdl.predict_proba(sc.transform(X[miss]))[:, 1]
                cur.loc[miss, v] = (rng.random(miss.sum()) < pr).astype(float)
            else:  # cat3
                cats = CATS[v]
                yi = y.values[obs].astype(int)
                sc = StandardScaler().fit(X[obs])
                mdl = LogisticRegression(max_iter=500, C=1.0, solver="lbfgs")
                mdl.fit(sc.transform(X[obs]), yi)
                pr = mdl.predict_proba(sc.transform(X[miss]))
                cur.loc[miss, v] = sample_cat(pr, mdl.classes_, rng).astype(float)
    return cur[TARGETS].copy()



def one(k):
    cur = run_chain(SEED + k)
    cur.insert(0, "imputation", k)
    cur.insert(0, "ID12", d0["ID12"].values)
    return cur


if __name__ == "__main__":
    t0 = time.time()
    outs = []
    for k in range(1, M + 1):
        cur = run_chain(SEED + k)
        cur.insert(0, "imputation", k)
        cur.insert(0, "ID12", d0["ID12"].values)
        outs.append(cur)
        print(f"imputation {k}/{M} done ({time.time()-t0:.0f}s)", flush=True)
    out = pd.concat(outs, ignore_index=True)
    out.to_csv(f"{BASE}/s1_mice_imputed.csv", index=False)
    print("saved s1_mice_imputed.csv", out.shape, "elapsed", round(time.time() - t0, 1))
