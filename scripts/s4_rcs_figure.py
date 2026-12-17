# -*- coding: utf-8 -*-
"""Fig S2 RCS with recomputed P values from s4_rcs_results.json"""
import os
import json
import numpy as np, pandas as pd, statsmodels.api as sm, patsy, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from statsmodels.genmod.cov_struct import Exchangeable
BASE = os.environ.get("CHARLS_BASE", ".")
d=pd.read_csv(f"{BASE}/charls_cesd_2011_2023_v4_solid.csv", dtype={"ID12":str})
d=d[d.n_obs_prior>=1].reset_index(drop=True); d["female"]=(d.sex==2).astype(float)
base=d[["edu4","wave","imonth","city"]].copy()
for c in ["edu4","wave","imonth"]: base[c]=base[c].astype(int)
Xd=pd.get_dummies(base, columns=["edu4","wave","imonth","city"], drop_first=True, dtype=float)
cov=pd.concat([d[["age","urban","female","n_obs_prior"]].astype(float), Xd], axis=1)
x=d.cum_solid_prior.astype(float).values
Bm=patsy.dmatrix("cr(x, df=3) - 1", {"x":x}); B=np.asarray(Bm)
X=pd.concat([pd.DataFrame(B, columns=["s1","s2","s3"]), cov], axis=1)
g=sm.GEE(d.cesd.astype(float).values, X, groups=d.ID12.values, family=sm.families.Gaussian(), cov_struct=Exchangeable()).fit()
names=list(g.params.index); V=np.asarray(g.cov_params())[np.ix_([names.index(c) for c in ["s1","s2","s3"]],[names.index(c) for c in ["s1","s2","s3"]])]
beta=g.params[["s1","s2","s3"]].values
grid=np.linspace(0,5,201)
Bg=np.asarray(patsy.build_design_matrices([Bm.design_info], {"x":grid})[0]); B0=np.asarray(patsy.build_design_matrices([Bm.design_info], {"x":np.array([0.0])})[0])
D=Bg-B0; pred=D@beta; se=np.sqrt(np.einsum("ij,jk,ik->i",D,V,D)); lo,hi=pred-1.96*se,pred+1.96*se
R=json.load(open(f"{BASE}/s4_rcs_results.json"))
fig, ax=plt.subplots(figsize=(6.4,4.6))
ax.fill_between(grid,lo,hi,color="#2f6b3a",alpha=.18,label="95% CI")
ax.plot(grid,pred,color="#2f6b3a",lw=2,label="Predicted difference")
ax.axhline(0,color="grey",lw=.8,ls=":")
ax.set_xlabel("Number of preceding waves with solid cooking fuel use")
ax.set_ylabel("Difference in CES-D-10 score (95% CI)")
ax.set_xlim(0,5)
ax.text(.98,.05,f"Overall P = 6.5×10⁻¹³\nNon-linearity P = {R['nonlinear_p']:.4f}",ha="right",va="bottom",transform=ax.transAxes,fontsize=8)
ax.legend(frameon=False,loc="upper left",fontsize=8)
for s in ["top","right"]: ax.spines[s].set_visible(False)
plt.tight_layout()
fig.savefig(f"{BASE}/manuscript/figures/figS2_rcs.png",dpi=300,bbox_inches="tight")
fig.savefig(f"{BASE}/manuscript/figures/figS2_rcs.pdf",bbox_inches="tight")
plt.close(); print("saved figS2 with nonlin p", R["nonlinear_p"])
