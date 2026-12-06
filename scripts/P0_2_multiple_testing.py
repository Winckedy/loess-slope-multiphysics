# -*- coding: utf-8 -*-
"""P0-2: multiple-testing correction over the full hypothesis-test inventory.

Families (pre-specified):
  F1_primary_te   rain->dtilt TE, all sites, lags 0-10 (pre-registered main TE hypothesis)
  F2_reverse_te   dtilt->rain TE (reverse/asymmetry checks)
  F3_pwp_chain_te rain->pwp and pwp->dtilt (exploratory chain)
  F4_ccm_primary  CCM significance, rain cross-mapped from dtilt manifold (primary)
  F5_ccm_reverse  CCM reverse direction (exploratory)
BH-FDR within each family + across-all; max-statistic note for lag selection.
Empirical p for TE recomputed as (1+b)/401 (P0-1 convention).
"""
import os, sys, json
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, "results", "P0_2_Multiple_Testing")
res = json.load(open(os.path.join(ROOT, "results", "loess_advanced.json"),
                     encoding="utf-8"))
SITES = ["Xiji", "Qingyang", "Tianshui"]
rows = []

# ---- TE families (lags 0-10, both directions, incl. pwp chains) ----
for s in SITES:
    for direction, prof in res["te"][s].items():
        for lag, v in prof.items():
            z = v["z"]
            p = v.get("p", np.nan)
            if not np.isfinite(p):
                continue
            b = int(round(p * 400))
            p_emp = (1 + b) / 401
            fam = ("F1_primary_te" if direction == "rain_to_dtilt" else
                   "F2_reverse_te" if direction == "dtilt_to_rain" else "F3_pwp_chain_te")
            rows.append(dict(site=s, method="TE", direction=direction,
                             variable="dtilt" if "dtilt" in direction else
                                      ("pwp" if "pwp" in direction else "rain"),
                             lag=int(lag), statistic=round(float(z), 3),
                             p_raw=p_emp, test_family=fam,
                             hypothesis_type="primary" if fam == "F1_primary_te" else
                             ("reverse" if fam == "F2_reverse_te" else "exploratory")))

# ---- CCM families (best-lag significance tests) ----
for s in SITES:
    for key, fam, htype in (("significance_rain_from_dtilt", "F4_ccm_primary", "primary"),
                            ("significance_dtilt_from_rain", "F5_ccm_reverse", "exploratory")):
        v = res["ccm"][s][key]
        p = float(v["p"])
        b = int(round(p * 200))
        rows.append(dict(site=s, method="CCM", direction=key.split("significance_")[1],
                         variable="rain" if "rain_from" in key else "dtilt",
                         lag=int(v["best_lag"]), statistic=round(float(v["skill"]), 4),
                         p_raw=(1 + b) / 201, test_family=fam, hypothesis_type=htype,
                         note="max-statistic over 200 random-phase surrogates within "
                              "+-2 d of data best lag (lag selection already penalised)"))

df = pd.DataFrame(rows)
df.to_csv(os.path.join(OUT, "all_hypothesis_tests.csv"), index=False)


def bh(p):
    p = np.asarray(p, float)
    n = len(p)
    o = np.argsort(p)
    q = p[o] * n / (np.arange(n) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n)
    out[o] = np.minimum(q, 1)
    return out


df["p_bh_within_family"] = df.groupby("test_family")["p_raw"].transform(
    lambda x: bh(x.values))
df["p_bh_all"] = bh(df["p_raw"].values)
df["significant_raw"] = df["p_raw"] < 0.05
df["significant_bh_family"] = df["p_bh_within_family"] < 0.05
df["significant_bh_all"] = df["p_bh_all"] < 0.05
df.to_csv(os.path.join(OUT, "multiple_testing_adjusted.csv"), index=False)

summary = (df.groupby(["test_family"])
             .agg(n_tests=("p_raw", "size"),
                  n_sig_raw=("significant_raw", "sum"),
                  n_sig_bh_family=("significant_bh_family", "sum"),
                  n_sig_bh_all=("significant_bh_all", "sum"),
                  min_p_raw=("p_raw", "min"),
                  min_p_bh=("p_bh_within_family", "min"))
             .reset_index())
summary.to_csv(os.path.join(OUT, "multiple_testing_summary.csv"), index=False)
print(summary.to_string(index=False))
print("\n--- flagged case: rain->pwp, Xiji, p_raw=0.048 ---")
flag = df[(df.site == "Xiji") & (df.method == "TE") &
          (df.direction == "rain_to_pwp") & (df.p_raw < 0.06)]
print(flag.to_string(index=False))
json.dump(dict(n_tests=int(len(df)),
               families=summary.to_dict(orient="records")),
          open(os.path.join(OUT, "P0_2_meta.json"), "w"), indent=1)
