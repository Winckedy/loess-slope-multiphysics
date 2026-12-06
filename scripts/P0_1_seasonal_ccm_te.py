# -*- coding: utf-8 -*-
"""P0-1: CCM / TE robustness under seasonal control.

Baseline reproduction (fixed seeds, same params as run_main_pipeline.py)
-> sin/cos deseasonalisation of rain and tilt-increment
-> re-run CCM + TE on raw and deseasonalised series
-> additional seasonality-preserving (circular-shift) surrogate check for CCM
-> empirical p = (1 + b) / (B + 1).

Outputs -> P0_Experiments/P0_1_CCM_TE/
Seeds: CCM surrogates 11/12 (raw/deseason), TE 21/22, shift-check 31/32.
"""
import os, sys, json
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "src"))
import ccm, transfer_entropy as temod  # noqa: E402

OUT = os.path.join(ROOT, "results", "P0_1_CCM_TE")
SITES = ["Xiji", "Qingyang", "Tianshui"]
SEGMENTS = {"Xiji": None, "Qingyang": ("2023-12-07", "2025-10-27"),
            "Tianshui": ("2025-04-18", "2025-10-27")}


def load_site(s):
    d = pd.read_csv(os.path.join(ROOT, "results", f"daily_{s}.csv"),
                    parse_dates=["date"])
    if SEGMENTS[s]:
        d = d[(d["date"] >= SEGMENTS[s][0]) & (d["date"] <= SEGMENTS[s][1])]
    d = d.reset_index(drop=True)
    d["dtilt"] = d["tiltx"].pow(2).add(d["tilty"].pow(2)).pow(0.5).diff()
    d["doy"] = d["date"].dt.dayofyear
    return d.dropna(subset=["rain", "dtilt"]).reset_index(drop=True)


def deseasonalise(d, col):
    """S(t) = a sin(2 pi doy/365.25) + b cos(2 pi doy/365.25); return residual."""
    doy = d["doy"].values
    X = np.column_stack([np.sin(2 * np.pi * doy / 365.25),
                         np.cos(2 * np.pi * doy / 365.25)])
    beta, *_ = np.linalg.lstsq(X, d[col].values, rcond=None)
    fit = X @ beta
    resid = d[col].values - fit
    # variance explained by the seasonal model
    r2 = 1 - resid.var() / d[col].values.var()
    return pd.Series(resid), pd.Series(fit), float(r2)


rows_ccm, rows_te, rows_shift = [], [], []

for s in SITES:
    d = load_site(s)
    n = len(d)
    # ---------- variables ----------
    rain_raw = d["rain"].values
    dtilt_raw = d["dtilt"].values
    rain_ds, rain_fit, r2_rain = deseasonalise(d, "rain")
    dtilt_ds, dtilt_fit, r2_dtilt = deseasonalise(d, "dtilt")

    wet_raw = (rain_raw > 0).astype(int)
    xbin_raw = (dtilt_raw > np.nanmedian(dtilt_raw)).astype(int)
    wet_ds = (rain_ds > 0).astype(int).values
    xbin_ds = (dtilt_ds > np.nanmedian(dtilt_ds)).astype(int).values

    # ---------- CCM: raw (baseline reproduction) ----------
    ccm_raw = ccm.ccm_significance(dtilt_raw, rain_raw, E=3, lags=range(0, 15),
                                   n_surr=200, seed=11)
    rows_ccm.append(dict(site=s, version="raw", n=n, E=3, tau=1,
                         best_lag=ccm_raw["best_lag"], skill=round(ccm_raw["skill"], 4),
                         surr_p95=round(ccm_raw["surr_p95"], 4), z=round(ccm_raw["z"], 2),
                         p=round(ccm_raw["p"], 4)))
    # ---------- CCM: deseasonalised ----------
    ccm_ds = ccm.ccm_significance(dtilt_ds.values, rain_ds.values, E=3,
                                  lags=range(0, 15), n_surr=200, seed=12)
    rows_ccm.append(dict(site=s, version="deseasonalised", n=n, E=3, tau=1,
                         best_lag=ccm_ds["best_lag"], skill=round(ccm_ds["skill"], 4),
                         surr_p95=round(ccm_ds["surr_p95"], 4), z=round(ccm_ds["z"], 2),
                         p=round(ccm_ds["p"], 4)))
    # ---------- CCM: circular-shift (seasonality-preserving) surrogate ----------
    rng = np.random.default_rng(31)
    B = 200
    real = ccm.lagged_ccm(dtilt_raw, rain_raw, E=3, lags=range(0, 15))
    bl = max(real, key=lambda L: real[L] if np.isfinite(real[L]) else -np.inf)
    mf = ccm.Manifold(dtilt_raw, 3)
    cnt = 0
    for b in range(B):
        sh = np.roll(rain_raw, rng.integers(30, n - 30))
        sk = max(mf.skill(ccm._shift(n, sh, L)) for L in
                 range(max(0, bl - 2), min(14, bl + 2) + 1))
        cnt += sk >= real[bl]
    p_shift = (1 + cnt) / (B + 1)
    rows_shift.append(dict(site=s, n=n, best_lag=int(bl), skill=round(real[bl], 4),
                           B=B, exceed=cnt, p_empirical=round(p_shift, 4)))

    # ---------- TE: raw + deseasonalised ----------
    te_raw = temod.te_profile(wet_raw, xbin_raw, lags=range(0, 11), n_surr=400, seed=21)
    te_ds = temod.te_profile(wet_ds, xbin_ds, lags=range(0, 11), n_surr=400, seed=22)
    for ver, prof in (("raw", te_raw), ("deseasonalised", te_ds)):
        for lag, v in prof.items():
            z = v["z"]
            # te_binary surrogates are circular shifts (autocorrelation-preserving);
            # empirical corrected p = (1+b)/(B+1), b recovered from the raw tail freq
            b = int(round(v["p"] * 400)) if np.isfinite(v["p"]) else 0
            p_emp = (1 + b) / 401
            rows_te.append(dict(site=s, version=ver, direction="rain_to_dtilt",
                                lag=int(lag), z=round(float(z), 3),
                                p_raw=round(float(v["p"]), 4),
                                p_empirical=round(p_emp, 4)))
        rev = temod.te_profile(xbin_raw if ver == "raw" else xbin_ds,
                               wet_raw if ver == "raw" else wet_ds,
                               lags=range(0, 11), n_surr=400,
                               seed=21 if ver == "raw" else 22)
        for lag, v in rev.items():
            z = v["z"]
            b = int(round(v["p"] * 400)) if np.isfinite(v["p"]) else 0
            p_emp = (1 + b) / 401
            rows_te.append(dict(site=s, version=ver, direction="dtilt_to_rain",
                                lag=int(lag), z=round(float(z), 3),
                                p_raw=round(float(v["p"]), 4),
                                p_empirical=round(p_emp, 4)))
    print(s, "done", flush=True)

pd.DataFrame(rows_ccm).to_csv(os.path.join(OUT, "ccm_raw_and_deseasonalized_results.csv"),
                              index=False)
pd.DataFrame(rows_te).to_csv(os.path.join(OUT, "te_raw_and_deseasonalized_results.csv"),
                             index=False)
pd.DataFrame(rows_shift).to_csv(os.path.join(OUT, "surrogate_shift_test_results.csv"),
                                index=False)

summary = dict(seeds=dict(ccm_raw=11, ccm_deseason=12, te_raw=21, te_deseason=22,
                          shift=31),
               seasonal_model="S(t)=a*sin(2*pi*doy/365.25)+b*cos(2*pi*doy/365.25), OLS per variable per site",
               empirical_p="(1+b)/(B+1); CCM random-phase B=200; CCM shift B=200; TE circular-shift B=400",
               r2_seasonal_rain={}, r2_seasonal_dtilt={})
for s in SITES:
    d = load_site(s)
    _, _, r2r = deseasonalise(d, "rain")
    _, _, r2d = deseasonalise(d, "dtilt")
    summary["r2_seasonal_rain"][s] = round(r2r, 4)
    summary["r2_seasonal_dtilt"][s] = round(r2d, 4)
json.dump(summary, open(os.path.join(OUT, "P0_1_meta.json"), "w"), indent=1)
print("P0-1 complete")
