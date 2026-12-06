# -*- coding: utf-8 -*-
"""P0-2b: BH re-run of the primary TE family (F1) with B=5000 surrogates.

Motivation: with B=400 the empirical p floor is 0.0025, but BH over 33 tests
requires rank-1 p <= 0.0015, i.e. F1 could never pass regardless of effect
size. Inflating B removes the granularity artefact (pre-specified remedy).
"""
import os, sys, json
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "src"))
import transfer_entropy as temod  # noqa: E402

OUT = os.path.join(ROOT, "results", "P0_2_Multiple_Testing")
SITES = ["Xiji", "Qingyang", "Tianshui"]
SEG = {"Xiji": None, "Qingyang": ("2023-12-07", "2025-10-27"),
       "Tianshui": ("2025-04-18", "2025-10-27")}
B = 5000

rows = []
for s in SITES:
    d = pd.read_csv(os.path.join(ROOT, "results", f"daily_{s}.csv"),
                    parse_dates=["date"])
    if SEG[s]:
        d = d[(d["date"] >= SEG[s][0]) & (d["date"] <= SEG[s][1])]
    d = d.reset_index(drop=True)
    d["dtilt"] = d["tiltx"].pow(2).add(d["tilty"].pow(2)).pow(0.5).diff()
    ok = d.dropna(subset=["rain", "dtilt"]).reset_index(drop=True)
    dtilt = ok["dtilt"].values
    wet = (ok["rain"].values > 0).astype(int)
    xbin = (dtilt > np.median(dtilt)).astype(int)
    for lag in range(11):
        v = temod.te_binary(wet, xbin, lag, n_surr=B, seed=900 + lag)
        p_emp = (1 + int(round(v["p"] * B))) / (B + 1)
        rows.append(dict(site=s, method="TE", direction="rain_to_dtilt",
                         variable="dtilt", lag=lag, statistic=round(v["z"], 3),
                         p_raw=p_emp, test_family="F1_primary_te",
                         hypothesis_type="primary", B=B))
    print(s, "done", flush=True)

df = pd.DataFrame(rows)


def bh(p):
    p = np.asarray(p, float)
    n = len(p)
    o = np.argsort(p)
    q = p[o] * n / (np.arange(n) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n)
    out[o] = np.minimum(q, 1)
    return out


df["p_bh_within_family"] = bh(df["p_raw"].values)
df["significant_bh_family"] = df["p_bh_within_family"] < 0.05
df.to_csv(os.path.join(OUT, "F1_primary_te_B5000.csv"), index=False)
print(df[df.p_raw < 0.10].to_string(index=False))
print("BH-survivors:", df[df.significant_bh_family].to_string(index=False))
json.dump(dict(B=B, n=int(len(df)),
               survivors=df[df.significant_bh_family].to_dict(orient="records")),
          open(os.path.join(OUT, "P0_2b_meta.json"), "w"), indent=1)
