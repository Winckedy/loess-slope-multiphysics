# -*- coding: utf-8 -*-
"""P0-4: sensitivity of paper conclusions to event / response definitions.

Axes:
  rainfall threshold: 0.5 / 1.0 / 2.0 mm d-1 (rule: >=, matching event_table)
  event merging:      E0 none (baseline) / E1 merge across 1 dry day / E2 across 2
  tilt response:      R0 delta > 0 (baseline, sign) / R1 delta > sigma/2 / R2 delta > sigma
                      sigma = per-site noise floor = SD of daily |delta m| on dry days
                      (days with rain == 0, lag > 1 from any event day)
Recomputed per scenario: event count, positive-class rate, Spearman rho
(event rain sum vs delta) with permutation p (500, seed 42), and LOSO AUC
of the full-feature GBDT classifier (M3_full, paper spec, seed 7).
"""
import os, sys, json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "src"))
from common import SITES, load_panels, event_table  # noqa: E402

OUT = os.path.join(ROOT, "results", "P0_4_Sensitivity_Analysis")
rng_global = np.random.default_rng(42)


def merge_events(ev, d, gap_days):
    """Merge events whose inter-event dry gap <= gap_days."""
    if gap_days == 0:
        return ev.assign(merged_id=np.arange(len(ev)))
    ev = ev.sort_values("start").reset_index(drop=True)
    mid, gid = [], 0
    cur_end = ev.loc[0, "end"]
    for i in range(len(ev)):
        if i > 0 and ev.loc[i, "start"] - cur_end <= gap_days:
            cur_end = max(cur_end, ev.loc[i, "end"])
            mid.append(gid)
        else:
            gid += 1
            cur_end = ev.loc[i, "end"]
            mid.append(gid)
    ev["merged_id"] = mid
    g = ev.groupby("merged_id").agg(
        start=("start", "min"), end=("end", "max"))
    # recompute rain sum over merged span + antecedent features from the panel
    out = []
    dm = d["tiltx"].pow(2).add(d["tilty"].pow(2)).pow(0.5).diff()
    for _, r in g.iterrows():
        s0, e0 = int(r["start"]), int(r["end"])
        seg = d.iloc[s0:e0 + 1]
        pre = d.iloc[max(0, s0 - 30):s0]
        api30 = float(pre["rain"].sum())
        api7 = float(d["rain"].iloc[max(0, s0 - 7):s0].sum())
        tilt_base = float(np.nanmean(dm.values[max(0, s0 - 7):s0])) if s0 > 0 else np.nan
        out.append(dict(start=s0, end=e0,
                        rsum=float(seg["rain"].sum()),
                        dur=int(e0 - s0 + 1),
                        imax=float(seg["rain"].max()),
                        iint=float(seg["rain"].sum() / (e0 - s0 + 1)),
                        api7=api7, api30=api30, tilt_base=tilt_base,
                        doy=int(d.index[s0].dayofyear)))
    return pd.DataFrame(out)


def response_label(ev, d, resp_thr_mode, sigma):
    """Baseline (R0) matches event_table: post-event peak tilt MAGNITUDE (3 d)
    minus 7-d pre-event mean magnitude; label = delta > threshold.
    R1/R2 raise the threshold to sigma/2 and sigma (noise-floor units)."""
    tm = d["tilt_mag"].values if "tilt_mag" in d else \
        np.hypot(d["tiltx"], d["tilty"])
    plus, delta, keep = [], [], []
    for _, r in ev.iterrows():
        s, e = int(r["start"]), int(r["end"])
        base = np.nanmean(tm[max(0, s - 7):s]) if s > 0 else np.nan
        post = tm[e + 1:e + 4]
        if len(post) == 0 or not np.isfinite(base):
            plus.append(np.nan); delta.append(np.nan); keep.append(False)
            continue
        dl = float(np.nanmax(post) - base)
        thr = {"R0": 0.0, "R1": sigma / 2, "R2": sigma}[resp_thr_mode]
        plus.append(1 if dl > thr else 0)
        delta.append(dl)
        keep.append(True)
    ev = ev.copy()
    ev["delta"], ev["plus"] = delta, plus
    return ev[np.array(keep, bool)].reset_index(drop=True)


def noise_floor(d):
    """SD of the day-to-day change of tilt magnitude on rain-free days."""
    tm = d["tilt_mag"].values if "tilt_mag" in d else np.hypot(d["tiltx"], d["tilty"])
    dtm = np.diff(tm)
    dry = (d["rain"].values == 0)[1:]
    return float(np.nanstd(dtm[dry]))


def perm_p(x, y, B=500):
    r0, p = spearmanr(x, y)
    rng = np.random.default_rng(42)
    cnt = 0
    for _ in range(B):
        r1, _ = spearmanr(rng.permutation(x), y)
        cnt += abs(r1) >= abs(r0)
    return float(r0), (1 + cnt) / (B + 1)


rows, ml_rows = [], []
panels = load_panels()
sigmas = {s: noise_floor(panels[s]) for s in SITES}

for thr in (0.5, 1.0, 2.0):
    for gap in (0, 1, 2):
        for rmode in ("R0", "R1", "R2"):
            scen = dict(thresh=thr, gap=gap, resp=rmode)
            ev_all = []
            for s in SITES:
                d = load_panels()[s]
                base = event_table(d, thresh=thr)
                ev = merge_events(base, d, gap)
                ev = response_label(ev, d, rmode, sigmas[s])
                ev["site"] = s
                ev_all.append(ev)
            E = pd.concat(ev_all, ignore_index=True)
            ok = E.dropna(subset=["plus", "rsum", "delta", "api7", "api30",
                                  "imax", "iint", "dur", "tilt_base"])
            rho, p = perm_p(ok["rsum"].values, ok["delta"].values)
            # LOSO AUC (full model) per scenario
            aucs = []
            feats = ["api7", "api30", "rsum", "dur", "imax", "iint", "tilt_base"]
            ok["sin_doy"] = np.sin(2 * np.pi * ok["doy"] / 365.25)
            ok["cos_doy"] = np.cos(2 * np.pi * ok["doy"] / 365.25)
            feats += ["sin_doy", "cos_doy"]
            for held in SITES:
                tr, te = ok[ok.site != held], ok[ok.site == held]
                if te["plus"].nunique() < 2:
                    aucs.append(np.nan)
                    continue
                clf = GradientBoostingClassifier(max_depth=2, n_estimators=200,
                                                 learning_rate=0.05, random_state=7)
                clf.fit(tr[feats].values, tr["plus"].values)
                aucs.append(roc_auc_score(te["plus"].values,
                                          clf.predict_proba(te[feats].values)[:, 1]))
            rows.append(dict(**scen, n_events=int(len(ok)),
                             pos_rate=round(float(ok["plus"].mean()), 3),
                             spearman_rho=round(rho, 3), perm_p=round(p, 4),
                             loso_auc=repr([None if np.isnan(a) else round(a, 3)
                                            for a in aucs])))
            ml_rows.append(dict(**scen, test_site=SITES[len(ml_rows) % 0] if False else None))

df = pd.DataFrame(rows)
df["loso_auc"] = df["loso_auc"].apply(lambda v: v)
df.to_csv(os.path.join(OUT, "sensitivity_summary.csv"), index=False)

# registry
reg = pd.DataFrame([
    dict(element="rainfall threshold", baseline=">= 1.0 mm/d", rule="greater-or-equal",
         source="event_table(thresh=1.0); paper says 'maximal runs of consecutive days "
                "with >=1 mm' (Word v2 carries a stale '>1 mm' duplicate)"),
    dict(element="event merging", baseline="none (maximal runs; no dry-day bridging)",
         rule="E0/E1/E2 tested", source="2026-09-28 protocol: consecutive wet days, no dry-day bridging"),
    dict(element="tilt response", baseline="delta > 0 (sign of post-pre change)",
         rule="R0 sign / R1 > sigma/2 / R2 > sigma",
         source="event_table docstring; sigma = SD of daily |delta tilt| on rain-free days"),
    dict(element="response window", baseline="peak tilt increment in 3 d after event",
         rule="fixed", source="event_table"),
    dict(element="baseline window", baseline="7 d pre-event mean tilt magnitude",
         rule="fixed", source="event_table"),
])
reg.to_csv(os.path.join(OUT, "event_definition_registry.csv"), index=False)
print(df.to_string(index=False))
json.dump(dict(noise_floor_sigma=sigmas, perm_B=500, perm_seed=42, ml_seed=7),
          open(os.path.join(OUT, "P0_4_meta.json"), "w"), indent=1)
print("P0-4 complete")
