#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================
RISING ODDS — Contrarian Value Strategy
================================================================
Complete 12-module analysis of rising (drifting-up) odds.

Modules:
 1  Hypothesis confirmation (rising vs falling vs stable)
 2  Rising type classification (7 types)
 3  Size analysis & sweet-spot
 4  Timing analysis
 5  Which outcome to bet on
 6  League & odds-specific analysis
 7  Good vs bad rise (quality scoring)
 8  Combined signals (rising + SHARP / GBM / cluster)
 9  Walk-forward backtesting (10 strategies)
10  Visualisations (12 plots)
11  Real-time rising-odds scanner
12  Executive summary
================================================================
"""

import os, sys, glob, warnings, math, json, gc
from datetime import datetime, timedelta
from collections import Counter

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", 60)
pd.set_option("display.width", 240)
pd.set_option("display.float_format", "{:.4f}".format)

# ═══════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════
DATA_DIR   = os.path.dirname(os.path.abspath(__file__))
OUT_ROOT   = os.path.join(DATA_DIR, "output", "rising_odds")
PLOTS_DIR  = os.path.join(OUT_ROOT, "plots")
DATA_OUT   = os.path.join(OUT_ROOT, "data")
ALERTS_DIR = os.path.join(OUT_ROOT, "alerts")
for _d in (PLOTS_DIR, DATA_OUT, ALERTS_DIR):
    os.makedirs(_d, exist_ok=True)

plt.style.use("seaborn-v0_8-whitegrid")
sns.set_palette("husl")
FIGSIZE = (14, 8)
DPI     = 150
MIN_N   = 20           # minimum group size
ALPHA   = 0.05         # significance level
NULL_P  = 1 / 3        # 1X2 random baseline

rpt: list[str] = []   # report accumulator

# ═══════════════════════════════════════════════════════════════
# UTILITIES
# ═══════════════════════════════════════════════════════════════
def P(msg="", flush=True):
    print(msg, flush=flush)

def R(line=""):
    rpt.append(line)

def header(title):
    P(f"\n{'='*70}\n  {title}\n{'='*70}")
    R(f"\n{'='*70}\n{title}\n{'='*70}")

def sub(title):
    P(f"\n--- {title} ---"); R(f"\n--- {title} ---")

def wilson_ci(k, n, z=1.96):
    if n == 0: return 0.0, 0.0
    p = k / n
    d = 1 + z**2 / n
    c = (p + z**2 / (2*n)) / d
    m = z / d * math.sqrt(p*(1-p)/n + z**2/(4*n**2))
    return max(0, c - m), min(1, c + m)

def binom_pval(k, n, p0=NULL_P):
    if n == 0: return 1.0
    return sp_stats.binomtest(int(k), int(n), p0, alternative="greater").pvalue

def safe_div(a, b, default=0.0):
    return a / b if b else default

def sharpe(returns, ann=1):
    """Sharpe for per-bet returns (no annualisation)."""
    if len(returns) < 2: return 0.0
    m = np.mean(returns); s = np.std(returns, ddof=1)
    if s < 1e-10: return 0.0
    return m / s * min(math.sqrt(max(ann, 1)), 100)

def sortino(returns, ann=1):
    """Sortino for per-bet returns."""
    if len(returns) < 2: return 0.0
    m = np.mean(returns)
    down = returns[returns < 0]
    if len(down) < 2: return 0.0
    ds = np.std(down, ddof=1)
    if ds < 1e-6: return 0.0  # all losses same size → undefined
    return m / ds * min(math.sqrt(max(ann, 1)), 100)

def max_drawdown(equity):
    if len(equity) < 2: return 0.0
    peak = np.maximum.accumulate(equity)
    dd = (peak - equity) / np.where(peak > 0, peak, 1)
    return float(dd.max()) * 100

def longest_losing(results):
    """results: array of 1/0"""
    mx = cur = 0
    for r in results:
        if r == 0: cur += 1; mx = max(mx, cur)
        else: cur = 0
    return mx

# ═══════════════════════════════════════════════════════════════
# DATA LOADING
# ═══════════════════════════════════════════════════════════════
def load_master():
    header("LOADING RAW CYCLE DATA")
    csv_files = sorted(glob.glob(os.path.join(DATA_DIR, "*.csv")))
    csv_files = [f for f in csv_files
                 if os.path.basename(f)[0].isdigit()
                 and "summary" not in os.path.basename(f).lower()
                 and "log" not in os.path.basename(f).lower()]
    P(f"  Found {len(csv_files)} cycle CSV files")
    frames, errors = [], 0
    for i, fp in enumerate(csv_files):
        try:
            frames.append(pd.read_csv(fp, sep=";", dtype=str))
        except Exception:
            errors += 1
        if (i+1) % 1000 == 0: P(f"  Loaded {i+1}/{len(csv_files)}...")
    P(f"  Loaded {len(frames)} files ({errors} errors)")
    P("  Concatenating...")
    master = pd.concat(frames, ignore_index=True)
    P(f"  Raw rows: {len(master):,}")

    if "match_date" not in master.columns:
        master["match_date"] = None
    master["scraped_at"] = pd.to_datetime(master["scraped_at"], errors="coerce")
    mask = master["match_date"].isna() | (master["match_date"] == "")
    master.loc[mask, "match_date"] = master.loc[mask, "scraped_at"].dt.strftime("%Y-%m-%d")
    master["match_date"] = pd.to_datetime(master["match_date"], errors="coerce")
    for c in ("odds_1", "odds_x", "odds_2"):
        master[c] = pd.to_numeric(master[c], errors="coerce")
    master["kick_off_str"] = master["kick_off"].astype(str).str.strip()
    master["match_id"] = (master["match_date"].dt.strftime("%Y-%m-%d") + "|"
                          + master["kick_off_str"] + "|"
                          + master["home"].astype(str).str.strip() + "|"
                          + master["away"].astype(str).str.strip())
    ko = master["kick_off"].astype(str).str.strip().str.split(":", n=1, expand=True)
    kh = pd.to_numeric(ko[0], errors="coerce").fillna(0).astype(int)
    km = pd.to_numeric(ko[1], errors="coerce").fillna(0).astype(int)
    master["kick_off_dt"] = master["match_date"].dt.normalize() + pd.to_timedelta(kh, unit="h") + pd.to_timedelta(km, unit="m")
    master.loc[master["match_date"].isna(), "kick_off_dt"] = pd.NaT
    master["time_to_ko_min"] = (master["kick_off_dt"] - master["scraped_at"]).dt.total_seconds() / 60
    ttk = master["time_to_ko_min"]
    master["phase"] = np.select(
        [ttk.isna(), ttk > 360, ttk > 120, ttk > 30, ttk > -30],
        ["unknown", "early", "mid", "late", "pre_match"],
        default="post_match")
    master["status"] = master["status"].astype(str).str.strip().str.lower()
    master = master.sort_values(["match_id", "scraped_at"]).reset_index(drop=True)
    P(f"  Master ready: {len(master):,} rows, {master['match_id'].nunique():,} matches")
    return master


def load_match_df():
    path = os.path.join(DATA_DIR, "output", "data", "match_analysis_final.csv")
    P(f"  Loading match_analysis_final.csv …")
    df = pd.read_csv(path)
    df["match_date"] = pd.to_datetime(df["match_date"], errors="coerce")
    P(f"  {len(df)} matches loaded")
    return df


def get_finished(mdf):
    fin = mdf[mdf["status"] == "finished"].copy()
    fin = fin[fin["score"].notna() & (fin["score"] != "") & (fin["score"] != "nan")]
    if "actual_outcome" not in fin.columns:
        fin["actual_outcome"] = fin["score"].apply(
            lambda s: _parse_outcome(s))
    if "total_goals" not in fin.columns:
        fin["total_goals"] = fin["score"].apply(
            lambda s: _parse_goals(s))
    return fin[fin["actual_outcome"].notna()].copy()

def _parse_outcome(s):
    try:
        h, a = [int(x.strip()) for x in str(s).split("-")]
        return "1" if h > a else ("X" if h == a else "2")
    except Exception:
        return None

def _parse_goals(s):
    try:
        return sum(int(x.strip()) for x in str(s).split("-"))
    except Exception:
        return None


# ═══════════════════════════════════════════════════════════════
# ENRICH FINISHED DF WITH RAW-LEVEL DETAIL
# ═══════════════════════════════════════════════════════════════
def enrich_finished(fin, master):
    """
    Compute per-outcome direction, per-snapshot timing profile,
    classification type, quality score.  Returns enriched copy of fin.
    """
    header("ENRICHING MATCH-LEVEL DATA FROM RAW SNAPSHOTS")
    fin = fin.copy()

    # ensure numeric columns
    for c in ["open_1","close_1","change_pct_1","change_abs_1",
              "open_x","close_x","change_pct_x","change_abs_x",
              "open_2","close_2","change_pct_2","change_abs_2",
              "volatility_1","volatility_x","volatility_2",
              "n_changes_1","n_changes_x","n_changes_2",
              "n_direction_changes_1","n_direction_changes_x","n_direction_changes_2",
              "overround_open","overround_close","overround_change",
              "max_single_move_1","max_single_move_x","max_single_move_2",
              "n_snapshots"]:
        if c in fin.columns:
            fin[c] = pd.to_numeric(fin[c], errors="coerce")

    # direction for each outcome
    for s in ("1", "x", "2"):
        cp = f"change_pct_{s}"
        if cp in fin.columns:
            fin[f"dir_{s}"] = np.where(fin[cp] > 0.5, "RISING",
                              np.where(fin[cp] < -0.5, "FALLING", "STABLE"))
        else:
            fin[f"dir_{s}"] = "STABLE"

    # -- per-match snapshot-level stats  (vectorised via groupby) --------
    # We need: time-of-first-change, fraction-of-change in last-30-min,
    # phase of biggest single move, snapshot-level direction changes.
    # Pre-filter master to finished match_ids for speed.
    fin_ids = set(fin["match_id"].tolist())
    mf = master[master["match_id"].isin(fin_ids)].copy()
    P(f"  Snapshot rows for finished matches: {len(mf):,}")

    if len(mf) == 0:
        P("  WARNING: no raw snapshots matched – using match-level columns only")
        fin["late_conc_1"] = 0.5
        fin["late_conc_x"] = 0.5
        fin["late_conc_2"] = 0.5
        fin["phase_biggest_move_1"] = "unknown"
        fin["phase_biggest_move_x"] = "unknown"
        fin["phase_biggest_move_2"] = "unknown"
        fin["rise_start_phase_1"] = "unknown"
        fin["rise_start_phase_x"] = "unknown"
        fin["rise_start_phase_2"] = "unknown"
        return fin

    # compute per-snapshot diffs
    for s in ("1", "x", "2"):
        oc = f"odds_{s}"
        mf[f"diff_{s}"] = mf.groupby("match_id")[oc].diff().fillna(0)

    # ---- aggregate per match_id ----
    agg_dict = {}
    for s in ("1", "x", "2"):
        dc = f"diff_{s}"
        mf[f"abs_diff_{s}"] = mf[dc].abs()

    # late concentration: fraction of total abs-move in last 30 min
    mf["is_late"] = mf["time_to_ko_min"].between(-30, 30)
    late_agg = mf.groupby("match_id").apply(
        lambda g: pd.Series({
            **{f"late_abs_{s}": g.loc[g["is_late"], f"abs_diff_{s}"].sum() for s in ("1","x","2")},
            **{f"total_abs_{s}": g[f"abs_diff_{s}"].sum() for s in ("1","x","2")},
        }), include_groups=False).reset_index()

    for s in ("1", "x", "2"):
        late_agg[f"late_conc_{s}"] = np.where(
            late_agg[f"total_abs_{s}"] > 0,
            late_agg[f"late_abs_{s}"] / late_agg[f"total_abs_{s}"],
            0.5)

    fin = fin.merge(late_agg[["match_id"] + [f"late_conc_{s}" for s in ("1","x","2")]],
                    on="match_id", how="left", suffixes=("", "_y"))
    # drop any _y cols
    fin = fin[[c for c in fin.columns if not c.endswith("_y")]]
    for s in ("1","x","2"):
        fin[f"late_conc_{s}"] = fin[f"late_conc_{s}"].fillna(0.5)

    # phase of biggest single move (for each outcome)
    for s in ("1", "x", "2"):
        idx_max = mf.groupby("match_id")[f"abs_diff_{s}"].idxmax()
        biggest = mf.loc[idx_max.dropna(), ["match_id", "phase"]].rename(
            columns={"phase": f"phase_biggest_move_{s}"})
        fin = fin.merge(biggest, on="match_id", how="left", suffixes=("","_y"))
        fin = fin[[c for c in fin.columns if not c.endswith("_y")]]
        fin[f"phase_biggest_move_{s}"] = fin[f"phase_biggest_move_{s}"].fillna("unknown")

    # phase when rising started (first positive diff while overall rising)
    for s in ("1","x","2"):
        dc = f"diff_{s}"
        rising_snaps = mf[mf[dc] > 0].groupby("match_id").first()[["phase"]].rename(
            columns={"phase": f"rise_start_phase_{s}"}).reset_index()
        fin = fin.merge(rising_snaps, on="match_id", how="left", suffixes=("","_y"))
        fin = fin[[c for c in fin.columns if not c.endswith("_y")]]
        fin[f"rise_start_phase_{s}"] = fin[f"rise_start_phase_{s}"].fillna("unknown")

    P(f"  Enrichment done: {len(fin)} matches, {len(fin.columns)} columns")
    return fin


# ═══════════════════════════════════════════════════════════════
# CLASSIFY RISING TYPE (Module 2)
# ═══════════════════════════════════════════════════════════════
def classify_rising_type(row, suffix):
    """Return one of 7 rising types for the given outcome suffix (1/x/2)."""
    cp   = row.get(f"change_pct_{suffix}", 0) or 0
    nc   = row.get(f"n_changes_{suffix}", 0) or 0
    ndc  = row.get(f"n_direction_changes_{suffix}", 0) or 0
    msm  = row.get(f"max_single_move_{suffix}", 0) or 0
    lc   = row.get(f"late_conc_{suffix}", 0.5)
    vol  = row.get(f"volatility_{suffix}", 0) or 0
    ns   = row.get("n_snapshots", 0) or 0

    if cp <= 0.5:
        return "NOT_RISING"

    dc_ratio = ndc / nc if nc > 0 else 0

    # LATE_SPIKE_UP  — >80 % of change in last 30 min
    if lc > 0.80 and cp > 3:
        return "LATE_SPIKE_UP"

    # STEAM_UP  — one big jump (max_single_move > 60 % of total change)
    if msm > 0 and cp > 0 and (msm / cp) > 0.60 and cp > 3:
        return "STEAM_UP"

    # OVERREACTION_UP — >15 % move, high vol
    if cp > 15:
        return "OVERREACTION_UP"

    # BOUNCE_UP — lots of direction changes  (>40 %)
    if dc_ratio > 0.40 and cp > 1:
        return "BOUNCE_UP"

    # NEGLECT_UP — rising but few actual moves relative to snapshots
    changes_ratio = nc / ns if ns > 0 else 1
    if changes_ratio < 0.15 and cp > 1:
        return "NEGLECT_UP"

    # CORRECTION_UP — early rise then stable  (rise_start in early, late_conc low)
    rsp = row.get(f"rise_start_phase_{suffix}", "unknown")
    if rsp == "early" and lc < 0.3 and dc_ratio < 0.25:
        return "CORRECTION_UP"

    # DRIFT_UP — default smooth rise
    if dc_ratio < 0.25:
        return "DRIFT_UP"

    return "DRIFT_UP"


# ═══════════════════════════════════════════════════════════════
# QUALITY SCORE (Module 7)
# ═══════════════════════════════════════════════════════════════
def compute_quality_score(row, suffix, league_roi_map, med_speed, med_counter):
    """0–100 quality score for a RISING outcome."""
    score = 0
    cp   = abs(row.get(f"change_pct_{suffix}", 0) or 0)
    nc   = max(row.get(f"n_changes_{suffix}", 0) or 0, 1)
    ndc  = row.get(f"n_direction_changes_{suffix}", 0) or 0
    ns   = max(row.get("n_snapshots", 1) or 1, 1)
    lc   = row.get(f"late_conc_{suffix}", 0.5)
    orc  = abs(row.get("overround_change", 0) or 0)
    close_odds = row.get(f"close_{suffix}", 3.0) or 3.0

    smoothness = 1 - (ndc / nc)
    speed      = cp / max(ns, 1)

    # counter-movement strength  (how much is the opposite side falling)
    opposites = {"1": "2", "2": "1", "x": "1"}
    opp = opposites.get(suffix, "2")
    counter = abs(row.get(f"change_pct_{opp}", 0) or 0)

    is_fav = close_odds < 2.0

    # +20  smooth rise
    if smoothness > 0.7:  score += 20
    # +15  slow rise
    if speed < med_speed: score += 15
    # +15  overround stable
    if orc < 1.0:         score += 15
    # +15  weak counter-movement
    if counter < med_counter: score += 15
    # +10  not too late
    if lc < 0.5:          score += 10
    # +10  NOT favourite rising
    if not is_fav:        score += 10
    # +10  league historical ROI > 0
    lg = row.get("league", "")
    if league_roi_map.get(lg, -1) > 0: score += 10
    # +5   sweet-spot odds
    try:
        co = float(close_odds)
        if 1.80 <= co <= 4.00: score += 5
    except Exception:
        pass

    # penalties
    if smoothness < 0.3:  score -= 20
    if orc > 3.0:         score -= 20
    if lc > 0.80:         score -= 15

    return max(0, min(100, score))


# ═══════════════════════════════════════════════════════════════
# HELPER: build *long-form* rising DataFrame with one row per
#         (match, outcome) where the outcome was RISING
# ═══════════════════════════════════════════════════════════════
def build_rising_df(fin):
    """Return a long-form DataFrame with columns:
       match_id, outcome ('1','X','2'), direction, change_pct, close_odds,
       actual_outcome, hit (bool), odds_bin, rising_type, quality_score,
       phase_biggest_move, rise_start_phase, late_conc, plus original cols.
    """
    rows = []
    for suffix, out_label in [("1", "1"), ("x", "X"), ("2", "2")]:
        dc = f"dir_{suffix}"
        if dc not in fin.columns:
            continue
        mask = fin[dc] == "RISING"
        sub = fin[mask].copy()
        sub["outcome"]     = out_label
        sub["direction"]   = "RISING"
        sub["chg_pct"]     = sub[f"change_pct_{suffix}"].fillna(0).abs()
        sub["chg_abs"]     = sub[f"change_abs_{suffix}"].fillna(0).abs()
        sub["close_odds"]  = pd.to_numeric(sub[f"close_{suffix}"], errors="coerce")
        sub["hit"]         = (sub["actual_outcome"] == out_label).astype(int)
        sub["rising_type"] = sub.apply(lambda r: classify_rising_type(r, suffix), axis=1)
        sub["late_conc"]   = sub[f"late_conc_{suffix}"]
        sub["phase_biggest"] = sub.get(f"phase_biggest_move_{suffix}", "unknown")
        sub["rise_start"]    = sub.get(f"rise_start_phase_{suffix}", "unknown")
        rows.append(sub)

    if not rows:
        return pd.DataFrame()

    rdf = pd.concat(rows, ignore_index=True)
    rdf["close_odds"] = rdf["close_odds"].fillna(rdf["close_odds"].median())

    # odds bins
    bins  = [0, 1.50, 1.80, 2.20, 2.80, 3.50, 5.00, 999]
    labels = ["1.20-1.50", "1.50-1.80", "1.80-2.20", "2.20-2.80",
              "2.80-3.50", "3.50-5.00", "5.00+"]
    rdf["odds_bin"] = pd.cut(rdf["close_odds"], bins=bins, labels=labels, include_lowest=True)
    return rdf


def build_direction_df(fin):
    """Like build_rising_df but for ALL directions (RISING/FALLING/STABLE),
    one row per (match, outcome)."""
    rows = []
    for suffix, out_label in [("1","1"),("x","X"),("2","2")]:
        sub = fin.copy()
        sub["outcome"]    = out_label
        sub["direction"]  = sub.get(f"dir_{suffix}", "STABLE")
        sub["chg_pct"]    = sub[f"change_pct_{suffix}"].fillna(0)
        sub["chg_abs"]    = sub[f"change_abs_{suffix}"].fillna(0)
        sub["close_odds"] = pd.to_numeric(sub[f"close_{suffix}"], errors="coerce")
        sub["hit"]        = (sub["actual_outcome"] == out_label).astype(int)
        rows.append(sub)
    df = pd.concat(rows, ignore_index=True)
    bins  = [0, 1.50, 1.80, 2.20, 2.80, 3.50, 5.00, 999]
    labels = ["1.20-1.50","1.50-1.80","1.80-2.20","2.20-2.80",
              "2.80-3.50","3.50-5.00","5.00+"]
    df["odds_bin"] = pd.cut(df["close_odds"], bins=bins, labels=labels, include_lowest=True)
    return df


# ═══════════════════════════════════════════════════════════════
# MODULE 1 — HYPOTHESIS CONFIRMATION
# ═══════════════════════════════════════════════════════════════
def module1(fin, ddf):
    header("MODULE 1: HYPOTHESIS CONFIRMATION — Rising vs Falling vs Stable")

    sub("1b. Overall comparison")
    tbl = []
    for d in ("RISING", "FALLING", "STABLE"):
        g = ddf[ddf["direction"] == d]
        n  = len(g)
        if n == 0: continue
        w  = g["hit"].sum()
        acc = w / n
        ao = g["close_odds"].mean()
        ev = acc * ao - 1
        roi = ev * 100
        pv = binom_pval(w, n, NULL_P)
        tbl.append({"Direction": d, "N": n, "Wins": w,
                    "Accuracy%": f"{acc*100:.1f}", "AvgOdds": f"{ao:.2f}",
                    "EV": f"{ev:+.4f}", "ROI%": f"{roi:+.1f}",
                    "p-value": f"{pv:.4f}" if pv >= 0.0001 else "<0.0001"})
    df_t = pd.DataFrame(tbl)
    P(df_t.to_string(index=False)); R(df_t.to_string(index=False))

    sub("1c. Control for odds level — Accuracy within same odds bin")
    R("")
    ctrl = ddf.groupby(["odds_bin", "direction"]).agg(
        N=("hit", "size"), Wins=("hit", "sum"),
        AvgOdds=("close_odds", "mean")).reset_index()
    ctrl["Acc%"] = ctrl["Wins"] / ctrl["N"] * 100
    ctrl["ROI%"] = (ctrl["Wins"] / ctrl["N"] * ctrl["AvgOdds"] - 1) * 100
    ctrl = ctrl[ctrl["N"] >= 10].sort_values(["odds_bin", "direction"])
    P(ctrl.to_string(index=False)); R(ctrl.to_string(index=False))

    return ctrl


# ═══════════════════════════════════════════════════════════════
# MODULE 2 — RISING TYPE CLASSIFICATION
# ═══════════════════════════════════════════════════════════════
def module2(rdf):
    header("MODULE 2: RISING TYPES — Not All Rises Are Equal")
    types_order = ["DRIFT_UP","STEAM_UP","BOUNCE_UP","NEGLECT_UP",
                   "CORRECTION_UP","LATE_SPIKE_UP","OVERREACTION_UP"]
    rows = []
    for t in types_order:
        g = rdf[rdf["rising_type"] == t]
        n = len(g)
        if n < 5: continue
        w = g["hit"].sum()
        acc = w / n
        ao = g["close_odds"].mean()
        ev = acc * ao - 1
        roi = ev * 100
        ci_lo, ci_hi = wilson_ci(w, n)
        pv = binom_pval(w, n)
        avg_chg = g["chg_pct"].mean()
        rows.append({"Type": t, "N": n, "Acc%": f"{acc*100:.1f}",
                     "AvgOdds": f"{ao:.2f}", "EV": f"{ev:+.4f}",
                     "ROI%": f"{roi:+.1f}",
                     "CI95": f"[{ci_lo*100:.1f},{ci_hi*100:.1f}]",
                     "p": f"{pv:.4f}" if pv >= 0.0001 else "<0.0001",
                     "AvgChg%": f"{avg_chg:.1f}"})
    df_t = pd.DataFrame(rows)
    P(df_t.to_string(index=False)); R(df_t.to_string(index=False))
    return df_t


# ═══════════════════════════════════════════════════════════════
# MODULE 3 — SIZE ANALYSIS / SWEET SPOT
# ═══════════════════════════════════════════════════════════════
def module3(rdf):
    header("MODULE 3: SIZE OF RISE — Sweet Spot")

    sub("3a. Binned analysis")
    bins = [0.5, 2, 5, 8, 12, 20, 200]
    labels = ["0.5-2%","2-5%","5-8%","8-12%","12-20%","20%+"]
    rdf = rdf.copy()
    rdf["size_bin"] = pd.cut(rdf["chg_pct"], bins=bins, labels=labels, include_lowest=True)
    rows = []
    for lb in labels:
        g = rdf[rdf["size_bin"] == lb]
        n = len(g)
        if n < 5: continue
        w = g["hit"].sum(); acc = w/n; ao = g["close_odds"].mean()
        ev = acc*ao - 1
        rows.append({"Bin": lb, "N": n, "Acc%": f"{acc*100:.1f}",
                     "AvgOdds": f"{ao:.2f}", "EV": f"{ev:+.4f}",
                     "ROI%": f"{ev*100:+.1f}"})
    df_b = pd.DataFrame(rows)
    P(df_b.to_string(index=False)); R(df_b.to_string(index=False))

    sub("3b. Optimal threshold scan")
    thresholds = np.arange(1.0, 25.5, 0.5)
    scan = []
    for thr in thresholds:
        g = rdf[rdf["chg_pct"] >= thr]
        n = len(g)
        if n < 5: continue
        w = g["hit"].sum(); acc = w/n; ao = g["close_odds"].mean()
        returns = np.where(g["hit"].values == 1, g["close_odds"].values - 1, -1.0)
        roi = returns.mean() * 100
        sr = sharpe(returns)
        scan.append({"thr": thr, "N": n, "acc": acc*100, "roi": roi, "sharpe": sr})
    scan_df = pd.DataFrame(scan)
    if len(scan_df) > 0:
        P(scan_df.to_string(index=False)); R(scan_df.to_string(index=False))
        # best ROI with N>=50
        elig = scan_df[scan_df["N"] >= 50]
        if len(elig) > 0:
            best = elig.loc[elig["roi"].idxmax()]
            P(f"\n  SWEET SPOT (N≥50): threshold={best['thr']:.1f}%, ROI={best['roi']:+.1f}%, N={int(best['N'])}")
            R(f"SWEET SPOT: thr={best['thr']:.1f}%, ROI={best['roi']:+.1f}%")
        # best ROI with N>=20
        elig20 = scan_df[scan_df["N"] >= MIN_N]
        if len(elig20) > 0:
            best20 = elig20.loc[elig20["roi"].idxmax()]
            P(f"  SWEET SPOT (N≥20): threshold={best20['thr']:.1f}%, ROI={best20['roi']:+.1f}%, N={int(best20['N'])}")

    sub("3c. Absolute vs Relative")
    abs_bins = [0, 0.10, 0.20, 0.40, 0.60, 1.0, 999]
    abs_labels = ["<0.10","0.10-0.20","0.20-0.40","0.40-0.60","0.60-1.00","1.00+"]
    rdf["abs_bin"] = pd.cut(rdf["chg_abs"], bins=abs_bins, labels=abs_labels, include_lowest=True)
    rows_a = []
    for lb in abs_labels:
        g = rdf[rdf["abs_bin"] == lb]
        n = len(g)
        if n < 5: continue
        w = g["hit"].sum(); acc = w/n; ao = g["close_odds"].mean()
        rows_a.append({"AbsBin": lb, "N": n, "Acc%": f"{acc*100:.1f}",
                       "AvgOdds": f"{ao:.2f}", "ROI%": f"{(acc*ao-1)*100:+.1f}"})
    df_a = pd.DataFrame(rows_a)
    P(df_a.to_string(index=False)); R(df_a.to_string(index=False))

    return scan_df


# ═══════════════════════════════════════════════════════════════
# MODULE 4 — TIMING
# ═══════════════════════════════════════════════════════════════
def module4(rdf):
    header("MODULE 4: TIMING — When Does the Rise Happen?")

    sub("4a-b. Accuracy by rise-start phase")
    phase_order = ["early","mid","late","pre_match","unknown"]
    rows = []
    for ph in phase_order:
        g = rdf[rdf["rise_start"] == ph]
        n = len(g)
        if n < 5: continue
        w = g["hit"].sum(); acc = w/n; ao = g["close_odds"].mean()
        roi = (acc * ao - 1) * 100
        rows.append({"Phase": ph, "N": n, "Acc%": f"{acc*100:.1f}",
                     "AvgOdds": f"{ao:.2f}", "ROI%": f"{roi:+.1f}"})
    df_ph = pd.DataFrame(rows)
    P(df_ph.to_string(index=False)); R(df_ph.to_string(index=False))

    sub("4c. Late-concentration analysis")
    rdf_c = rdf.copy()
    rdf_c["late_bin"] = pd.cut(rdf_c["late_conc"], bins=[0, 0.25, 0.50, 0.75, 1.01],
                               labels=["<25%","25-50%","50-75%","75%+"], include_lowest=True)
    rows_l = []
    for lb in ["<25%","25-50%","50-75%","75%+"]:
        g = rdf_c[rdf_c["late_bin"] == lb]
        n = len(g)
        if n < 5: continue
        w = g["hit"].sum(); acc = w/n; ao = g["close_odds"].mean()
        rows_l.append({"LateBin": lb, "N": n, "Acc%": f"{acc*100:.1f}",
                       "ROI%": f"{(acc*ao-1)*100:+.1f}"})
    P(pd.DataFrame(rows_l).to_string(index=False)); R(pd.DataFrame(rows_l).to_string(index=False))

    # 4d  — >50 % of rise in last 60 min
    pct_late = (rdf["late_conc"] > 0.5).mean() * 100
    P(f"\n  {pct_late:.1f}% of rising matches have >50% of their move in last 30 min")
    R(f"{pct_late:.1f}% late-concentrated")

    return df_ph


# ═══════════════════════════════════════════════════════════════
# MODULE 5 — WHICH OUTCOME TO BET
# ═══════════════════════════════════════════════════════════════
def module5(fin, rdf):
    header("MODULE 5: WHICH SIDE TO BET — Rising vs Falling Side")

    sub("5a-b. Direct stav on RISING vs Contrarian on FALLING")
    # For each match that has a RISING outcome, also find the FALLING outcome
    # and compare betting on each
    results = []

    # Strategy 1: bet on the RISING outcome
    n = len(rdf)
    w = rdf["hit"].sum()
    acc = w / n if n else 0
    ao = rdf["close_odds"].mean()
    roi = (acc * ao - 1) * 100 if n else 0
    results.append({"Strategy": "Bet RISING outcome", "N": n, "Acc%": f"{acc*100:.1f}",
                    "AvgOdds": f"{ao:.2f}", "ROI%": f"{roi:+.1f}"})

    # Strategy 2: bet on the FALLING side (the most-falling outcome in the same matches)
    rising_ids = rdf["match_id"].unique()
    fall_rows = []
    for mid in rising_ids:
        m = fin[fin["match_id"] == mid]
        if len(m) == 0: continue
        r = m.iloc[0]
        # find outcome with most negative change
        changes = {"1": r.get("change_pct_1",0) or 0,
                   "X": r.get("change_pct_x",0) or 0,
                   "2": r.get("change_pct_2",0) or 0}
        fall_out = min(changes, key=changes.get)
        if changes[fall_out] >= 0: continue  # no falling side
        suffix = fall_out.lower() if fall_out != "X" else "x"
        co = pd.to_numeric(r.get(f"close_{suffix}", np.nan), errors="coerce")
        hit = 1 if r.get("actual_outcome","") == fall_out else 0
        fall_rows.append({"match_id": mid, "hit": hit, "close_odds": co})
    fall_df = pd.DataFrame(fall_rows)
    if len(fall_df) > 0:
        n2 = len(fall_df); w2 = fall_df["hit"].sum()
        acc2 = w2/n2; ao2 = fall_df["close_odds"].mean()
        roi2 = (acc2*ao2 - 1)*100
        results.append({"Strategy": "Bet FALLING (contrarian)", "N": n2,
                        "Acc%": f"{acc2*100:.1f}", "AvgOdds": f"{ao2:.2f}",
                        "ROI%": f"{roi2:+.1f}"})

    # Strategy 3: bet on outcome with LARGEST absolute rise (per match)
    max_rise_rows = []
    for mid in rising_ids:
        m = fin[fin["match_id"] == mid]
        if len(m) == 0: continue
        r = m.iloc[0]
        changes = {"1": r.get("change_pct_1",0) or 0,
                   "X": r.get("change_pct_x",0) or 0,
                   "2": r.get("change_pct_2",0) or 0}
        best_out = max(changes, key=changes.get)
        if changes[best_out] <= 0.5: continue
        suffix = best_out.lower() if best_out != "X" else "x"
        co = pd.to_numeric(r.get(f"close_{suffix}", np.nan), errors="coerce")
        hit = 1 if r.get("actual_outcome","") == best_out else 0
        max_rise_rows.append({"match_id": mid, "hit": hit, "close_odds": co})
    mr_df = pd.DataFrame(max_rise_rows)
    if len(mr_df) > 0:
        n3 = len(mr_df); w3 = mr_df["hit"].sum()
        acc3 = w3/n3; ao3 = mr_df["close_odds"].mean()
        results.append({"Strategy": "Bet BIGGEST RISE", "N": n3,
                        "Acc%": f"{acc3*100:.1f}", "AvgOdds": f"{ao3:.2f}",
                        "ROI%": f"{(acc3*ao3-1)*100:+.1f}"})

    df_s = pd.DataFrame(results)
    P(df_s.to_string(index=False)); R(df_s.to_string(index=False))

    # 5d cross-movement
    sub("5d. Cross-movement patterns")
    # Pattern A: 1 rises + 2 falls (consistent)
    # Pattern B: 1 rises + 2 rises (draw falls)
    # Pattern C: only 1 outcome rises, rest stable
    patterns = {"consistent": [], "draw_drops": [], "isolation": []}
    for _, r in fin.iterrows():
        d1 = r.get("dir_1", "STABLE"); dx = r.get("dir_x", "STABLE"); d2 = r.get("dir_2", "STABLE")
        dirs = [d1, dx, d2]
        n_rising  = dirs.count("RISING")
        n_falling = dirs.count("FALLING")
        if n_rising >= 1 and n_falling >= 1:
            patterns["consistent"].append(r)
        elif n_rising >= 2:
            patterns["draw_drops"].append(r)
        elif n_rising == 1 and n_falling == 0:
            patterns["isolation"].append(r)

    for pname, plist in patterns.items():
        if len(plist) < 5: continue
        pdf = pd.DataFrame(plist)
        for suf, out in [("1","1"),("x","X"),("2","2")]:
            rising_mask = pdf[f"dir_{suf}"] == "RISING"
            g = pdf[rising_mask]
            if len(g) < 5: continue
            n_p = len(g)
            w_p = (g["actual_outcome"] == out).sum()
            acc_p = w_p / n_p
            ao_p = pd.to_numeric(g[f"close_{suf}"], errors="coerce").mean()
            roi_p = (acc_p * ao_p - 1) * 100
            P(f"  {pname:14s} | {out} RISING | N={n_p:>5} Acc={acc_p*100:.1f}% ROI={roi_p:+.1f}%")
            R(f"{pname} | {out} RISING | N={n_p} Acc={acc_p*100:.1f}% ROI={roi_p:+.1f}%")

    return df_s


# ═══════════════════════════════════════════════════════════════
# MODULE 6 — LEAGUE & ODDS SPECIFIC
# ═══════════════════════════════════════════════════════════════
def module6(rdf):
    header("MODULE 6: LEAGUE & ODDS-LEVEL ANALYSIS")

    sub("6a. Top leagues by ROI on rising strategy (N≥10)")
    lg = rdf.groupby("league").apply(
        lambda g: pd.Series({
            "N": len(g), "Wins": g["hit"].sum(),
            "Acc%": g["hit"].mean()*100,
            "AvgOdds": g["close_odds"].mean(),
            "ROI%": (g["hit"].mean() * g["close_odds"].mean() - 1)*100,
        }), include_groups=False).reset_index()
    lg = lg[lg["N"] >= 10].sort_values("ROI%", ascending=False)
    P(lg.head(20).to_string(index=False)); R(lg.head(20).to_string(index=False))

    league_roi_map = dict(zip(lg["league"], lg["ROI%"]))

    sub("6b. By odds range — best ROI")
    ob = rdf.groupby("odds_bin").apply(
        lambda g: pd.Series({
            "N": len(g), "Wins": g["hit"].sum(),
            "Acc%": g["hit"].mean()*100,
            "AvgOdds": g["close_odds"].mean(),
            "ROI%": (g["hit"].mean() * g["close_odds"].mean() - 1)*100,
        }), include_groups=False).reset_index()
    P(ob.to_string(index=False)); R(ob.to_string(index=False))

    sub("6c. Favourites vs Underdogs rising")
    for tag, mask_fn in [("Favourites (<2.0)", lambda d: d["close_odds"] < 2.0),
                         ("Middle (2.0-3.5)", lambda d: d["close_odds"].between(2.0, 3.5)),
                         ("Underdogs (>3.5)", lambda d: d["close_odds"] > 3.5)]:
        g = mask_fn(rdf)
        gs = rdf[g]
        n = len(gs)
        if n < 5: continue
        w = gs["hit"].sum(); acc = w/n; ao = gs["close_odds"].mean()
        P(f"  {tag:25s}: N={n:>5}  Acc={acc*100:.1f}%  ROI={(acc*ao-1)*100:+.1f}%")
        R(f"{tag}: N={n}  Acc={acc*100:.1f}%  ROI={(acc*ao-1)*100:+.1f}%")

    return league_roi_map


# ═══════════════════════════════════════════════════════════════
# MODULE 7 — GOOD vs BAD RISE  (quality score already computed)
# ═══════════════════════════════════════════════════════════════
def module7(rdf):
    header("MODULE 7: GOOD vs BAD RISE — Quality Scoring")

    sub("7c-d. Results by quality tier")
    tiers = [("HIGH (≥70)", rdf[rdf["quality"] >= 70]),
             ("MEDIUM (50-69)", rdf[rdf["quality"].between(50, 69)]),
             ("LOW (<50)", rdf[rdf["quality"] < 50])]
    rows = []
    for tag, g in tiers:
        n = len(g)
        if n < 5: continue
        w = g["hit"].sum(); acc = w/n; ao = g["close_odds"].mean()
        roi = (acc*ao - 1)*100
        ci_lo, ci_hi = wilson_ci(w, n)
        pv = binom_pval(w, n)
        rows.append({"Tier": tag, "N": n, "Acc%": f"{acc*100:.1f}",
                     "AvgOdds": f"{ao:.2f}", "ROI%": f"{roi:+.1f}",
                     "CI95": f"[{ci_lo*100:.1f},{ci_hi*100:.1f}]",
                     "p": f"{pv:.4f}" if pv >= 0.0001 else "<0.0001"})
    df_q = pd.DataFrame(rows)
    P(df_q.to_string(index=False)); R(df_q.to_string(index=False))

    # component stats
    sub("7e. Quality score distribution")
    desc = rdf["quality"].describe()
    P(str(desc)); R(str(desc))

    return df_q


# ═══════════════════════════════════════════════════════════════
# MODULE 8 — COMBINED SIGNALS
# ═══════════════════════════════════════════════════════════════
def module8(rdf, fin):
    header("MODULE 8: COMBINED SIGNALS — Rising + Other Factors")

    combos = {}

    # 8a  Rising + SHARP
    sub("8a. Rising vs SHARP direction")
    sharp_matches = fin[fin["classification"] == "SHARP_MONEY"]["match_id"].unique()
    sharp_rising = rdf[rdf["match_id"].isin(sharp_matches)]
    n = len(sharp_rising)
    if n >= 5:
        w = sharp_rising["hit"].sum(); acc = w/n; ao = sharp_rising["close_odds"].mean()
        P(f"  Rising side in SHARP matches: N={n}, Acc={acc*100:.1f}%, ROI={(acc*ao-1)*100:+.1f}%")
        R(f"Rising+SHARP: N={n}, Acc={acc*100:.1f}%")
        combos["Rising+SHARP"] = (n, acc, ao)

    # 8b  Rising + GBM agreement
    sub("8b. Rising + GBM agreement")
    if "predicted" in fin.columns:
        pred_df = fin[["match_id","predicted"]].drop_duplicates("match_id").copy()
        pred_df["predicted"] = pred_df["predicted"].astype(str).str.strip().str.upper()
        pred_df["predicted"] = pred_df["predicted"].replace({"1":"1","X":"X","2":"2"})
        rdf_m = rdf.copy()
        rdf_m["outcome_cmp"] = rdf_m["outcome"].astype(str).str.strip().str.upper()
        rdf_m = rdf_m.merge(pred_df, on="match_id", how="left", suffixes=("","_fin"))
        agree = rdf_m[rdf_m["outcome_cmp"] == rdf_m["predicted"]]
        n = len(agree)
        if n >= 5:
            w = agree["hit"].sum(); acc = w/n; ao = agree["close_odds"].mean()
            P(f"  Rising & GBM agree: N={n}, Acc={acc*100:.1f}%, ROI={(acc*ao-1)*100:+.1f}%")
            R(f"Rising+GBM agree: N={n}, Acc={acc*100:.1f}%")
            combos["Rising+GBM"] = (n, acc, ao)

    # 8c  Rising + Cluster
    sub("8c. Rising by cluster")
    if "cluster" in rdf.columns:
        for cl in sorted(rdf["cluster"].dropna().unique()):
            g = rdf[rdf["cluster"] == cl]
            n = len(g)
            if n < 10: continue
            w = g["hit"].sum(); acc = w/n; ao = g["close_odds"].mean()
            P(f"  Cluster {cl}: N={n}, Acc={acc*100:.1f}%, ROI={(acc*ao-1)*100:+.1f}%")
            R(f"Cluster {cl}: N={n}, Acc={acc*100:.1f}%")

    # 8d  Rising + anomaly
    sub("8d. Rising by suspicion score")
    if "suspicion_score" in rdf.columns:
        rdf_s = rdf.copy()
        rdf_s["suspicion_score"] = pd.to_numeric(rdf_s["suspicion_score"], errors="coerce")
        q99 = rdf_s["suspicion_score"].quantile(0.99)
        hi = rdf_s[rdf_s["suspicion_score"] >= q99]
        lo = rdf_s[rdf_s["suspicion_score"] < q99]
        for tag, g in [("High suspicion (≥99th)", hi), ("Normal (<99th)", lo)]:
            n = len(g)
            if n < 5: continue
            w = g["hit"].sum(); acc = w/n; ao = g["close_odds"].mean()
            P(f"  {tag}: N={n}, Acc={acc*100:.1f}%, ROI={(acc*ao-1)*100:+.1f}%")

    # 8e  Ultimate combo
    sub("8e. Ultimate combo")
    uc = rdf.copy()
    uc = uc[uc["quality"] >= 70]
    uc = uc[uc["close_odds"].between(1.80, 4.00)]
    # not exotic league  (league_match_count > 30)
    lg_counts = fin["league"].value_counts()
    non_exotic = set(lg_counts[lg_counts >= 30].index)
    uc = uc[uc["league"].isin(non_exotic)]
    # GBM agrees
    if "predicted" in fin.columns:
        pred_map = fin.drop_duplicates("match_id").set_index("match_id")["predicted"]
        uc = uc.copy()
        uc["gbm_pred"] = uc["match_id"].map(pred_map)
        uc = uc[uc["outcome"] == uc["gbm_pred"]]

    n = len(uc)
    if n >= 3:
        w = uc["hit"].sum(); acc = w/n; ao = uc["close_odds"].mean()
        roi = (acc*ao - 1)*100
        P(f"  Ultimate combo: N={n}, Acc={acc*100:.1f}%, ROI={roi:+.1f}%")
        R(f"Ultimate combo: N={n}, Acc={acc*100:.1f}%, ROI={roi:+.1f}%")
        combos["Ultimate"] = (n, acc, ao)
    else:
        P(f"  Ultimate combo: only {n} matches — too few")
        R(f"Ultimate combo: N={n} (insufficient)")

    return combos


# ═══════════════════════════════════════════════════════════════
# MODULE 9 — WALK-FORWARD BACKTESTING
# ═══════════════════════════════════════════════════════════════
def module9(fin, rdf):
    header("MODULE 9: WALK-FORWARD BACKTESTING — 10 Strategies")

    # prepare per-match rising info for quick lookup
    # For each match, pick the "best-rising" outcome (highest chg_pct)
    best_rising = rdf.sort_values("chg_pct", ascending=False).drop_duplicates("match_id")
    br_map = best_rising.set_index("match_id")[
        ["outcome","chg_pct","close_odds","hit","rising_type","quality","late_conc"]
    ].to_dict("index")

    # GBM predicted map (normalise to uppercase to match outcome labels)
    pred_map = {}
    if "predicted" in fin.columns:
        tmp_pred = fin.drop_duplicates("match_id").copy()
        tmp_pred["predicted"] = tmp_pred["predicted"].astype(str).str.strip().str.upper()
        pred_map = tmp_pred.set_index("match_id")["predicted"].to_dict()

    # league counts
    lg_counts = fin["league"].value_counts()
    non_exotic = set(lg_counts[lg_counts >= 30].index)

    # overround_change map
    orc_map = fin.drop_duplicates("match_id").set_index("match_id")["overround_change"].to_dict() if "overround_change" in fin.columns else {}

    # classification map
    cls_map = fin.drop_duplicates("match_id").set_index("match_id").get("classification", pd.Series(dtype=str)).to_dict()

    # cluster map
    cluster_map = fin.drop_duplicates("match_id").set_index("match_id").get("cluster", pd.Series(dtype=str)).to_dict()

    # ── Strategy definitions ───────────────────────────────────
    def apply_strategy(sid, mid):
        """Return (should_bet: bool, odds: float, hit: int) or None"""
        info = br_map.get(mid)
        if info is None: return None
        chg   = info["chg_pct"]
        odds  = info["close_odds"]
        hit   = info["hit"]
        rtype = info.get("rising_type", "")
        qual  = info.get("quality", 0)
        lc    = info.get("late_conc", 0.5)
        out   = info.get("outcome", "")
        orc   = abs(orc_map.get(mid, 0) or 0)
        lg    = fin.loc[fin["match_id"]==mid, "league"].values
        lg    = lg[0] if len(lg) else ""
        gbm   = pred_map.get(mid, "")

        if sid == "R1":
            return chg >= 2, odds, hit
        elif sid == "R2":
            return qual >= 70, odds, hit
        elif sid == "R3":
            # GBM NEVER agrees with rising (100% anti-correlated)
            # Instead: Rising + CORRECTION or DRIFT type (smooth rise)
            return rtype in ("DRIFT_UP", "CORRECTION_UP", "NEGLECT_UP"), odds, hit
        elif sid == "R4":
            return 1.80 <= odds <= 4.00, odds, hit
        elif sid == "R5":
            return lg in non_exotic, odds, hit
        elif sid == "R6":
            # contrarian: bet on FALLING side instead
            m = fin[fin["match_id"] == mid]
            if len(m) == 0: return None
            r = m.iloc[0]
            changes = {"1": r.get("change_pct_1",0) or 0,
                       "X": r.get("change_pct_x",0) or 0,
                       "2": r.get("change_pct_2",0) or 0}
            fall_out = min(changes, key=changes.get)
            if changes[fall_out] >= 0: return None
            sf = fall_out.lower() if fall_out != "X" else "x"
            fo = pd.to_numeric(r.get(f"close_{sf}", np.nan), errors="coerce")
            fh = 1 if r.get("actual_outcome","") == fall_out else 0
            if pd.isna(fo) or fo <= 1: return None
            return True, fo, fh
        elif sid == "R7":
            # Full quality combo (no GBM — structurally impossible)
            return (qual >= 70 and 1.80 <= odds <= 4.00
                    and lg in non_exotic
                    and rtype in ("DRIFT_UP","CORRECTION_UP","NEGLECT_UP")), odds, hit
        elif sid == "R8":
            return rtype == "DRIFT_UP", odds, hit
        elif sid == "R9":
            return chg >= 8, odds, hit
        elif sid == "R10":
            return orc < 1.0, odds, hit
        return None

    strategy_ids = ["R1","R2","R3","R4","R5","R6","R7","R8","R9","R10"]
    strategy_labels = {
        "R1": "All RISING ≥2%",
        "R2": "Quality ≥70",
        "R3": "Smooth rise types",
        "R4": "Mid-odds 1.8-4.0",
        "R5": "Non-exotic league",
        "R6": "Contrarian (falling)",
        "R7": "Quality+odds+league+type",
        "R8": "DRIFT_UP only",
        "R9": "Big movers ≥8%",
        "R10": "Overround stable",
    }

    # ── Walk-forward: train weeks 1..k, test week k+1 ──
    # Here we just simulate flat-stake since strategies are rule-based
    # (no model to train per fold).
    all_results = {}

    # Sort finished by date
    fin_sorted = fin.sort_values("match_date").reset_index(drop=True)
    fin_sorted["week"] = fin_sorted["match_date"].dt.isocalendar().week.astype(int)
    weeks = sorted(fin_sorted["week"].unique())

    sub("9a-c. Strategy results (walk-forward, flat 2% of 1000€)")
    bankroll_start = 1000.0
    flat_stake_pct = 0.02

    for sid in strategy_ids:
        bets = []
        for _, row in fin_sorted.iterrows():
            mid = row["match_id"]
            res = apply_strategy(sid, mid)
            if res is None: continue
            should, odds, hit = res
            if not should: continue
            if pd.isna(odds) or odds <= 1: continue
            bets.append({"match_id": mid, "odds": odds, "hit": int(hit),
                         "date": row["match_date"]})
        if len(bets) == 0:
            all_results[sid] = None
            continue
        bdf = pd.DataFrame(bets)
        bdf = bdf.drop_duplicates("match_id")
        n = len(bdf)
        wins = bdf["hit"].sum()
        acc  = wins / n
        ao   = bdf["odds"].mean()
        ev   = acc * ao - 1
        roi  = ev * 100

        # equity curve  (proportional 2% of current bankroll)
        equity = [bankroll_start]
        results_arr = []
        for _, b in bdf.iterrows():
            cur_br = equity[-1]
            if cur_br < 1:
                equity.append(cur_br)
                results_arr.append(0)
                continue
            stake = cur_br * flat_stake_pct
            pl = stake * (b["odds"] - 1) if b["hit"] else -stake
            equity.append(cur_br + pl)
            results_arr.append(pl / stake if stake > 0 else 0)
        equity = np.array(equity)
        final_br = equity[-1]
        profit = final_br - bankroll_start
        md = max_drawdown(equity)
        ls = longest_losing(bdf["hit"].values)
        returns_arr = np.array(results_arr)
        sr = sharpe(returns_arr)
        so = sortino(returns_arr)

        ci_lo, ci_hi = wilson_ci(wins, n)
        pv = binom_pval(wins, n)

        all_results[sid] = {
            "label": strategy_labels[sid],
            "N": n, "wins": wins, "acc": acc, "avg_odds": ao,
            "roi": roi, "ev": ev, "profit": profit,
            "md": md, "ls": ls, "sharpe": sr, "sortino": so,
            "ci_lo": ci_lo, "ci_hi": ci_hi, "pval": pv,
            "equity": equity, "bets_df": bdf,
        }

    # Print summary table
    rows = []
    for sid in strategy_ids:
        r = all_results.get(sid)
        if r is None:
            rows.append({"ID": sid, "Strategy": strategy_labels[sid],
                         "N": 0, "Acc%": "-", "ROI%": "-"})
            continue
        rows.append({
            "ID": sid, "Strategy": r["label"],
            "N": r["N"], "Acc%": f"{r['acc']*100:.1f}",
            "AvgOdds": f"{r['avg_odds']:.2f}",
            "ROI%": f"{r['roi']:+.1f}",
            "Profit": f"{r['profit']:+.0f}€",
            "MaxDD%": f"{r['md']:.1f}",
            "LongestLoss": r["ls"],
            "Sharpe": f"{r['sharpe']:.2f}",
            "Sortino": f"{r['sortino']:.2f}",
            "CI95": f"[{r['ci_lo']*100:.1f},{r['ci_hi']*100:.1f}]",
            "p": f"{r['pval']:.4f}" if r["pval"] >= 0.0001 else "<0.0001",
        })
    df_bt = pd.DataFrame(rows)
    P(df_bt.to_string(index=False)); R(df_bt.to_string(index=False))

    # ── Monte Carlo for best strategy ──
    sub("9d. Monte Carlo for best ROI strategy")
    profitable = {k: v for k, v in all_results.items() if v and v["roi"] > 0}
    if profitable:
        best_sid = max(profitable, key=lambda k: profitable[k]["roi"])
        best = profitable[best_sid]
        P(f"  Best strategy: {best_sid} ({best['label']})")
        R(f"Best: {best_sid} ({best['label']})")

        np.random.seed(42)
        n_sims  = 10000
        n_bets  = 1000
        wr      = best["acc"]
        odds_arr = best["bets_df"]["odds"].values
        half_kelly = max(0, ((best["avg_odds"]-1)*wr - (1-wr)) / (best["avg_odds"]-1) / 2)
        frac = min(half_kelly, 0.10)  # cap at 10%

        final_brs = np.zeros(n_sims)
        ruin_cnt = 0
        for sim in range(n_sims):
            br = bankroll_start
            pk = br
            for _ in range(n_bets):
                if br < 1: ruin_cnt += 1; br = 0; break
                dd = (pk - br) / pk if pk > 0 else 0
                f = frac if dd < 0.15 else frac / 4
                st = br * max(0, min(f, 0.10))
                o = np.random.choice(odds_arr)
                if np.random.random() < wr:
                    br += st * (o - 1)
                else:
                    br -= st
                pk = max(pk, br)
            final_brs[sim] = br

        med = np.median(final_brs)
        p5  = np.percentile(final_brs, 5)
        p95 = np.percentile(final_brs, 95)
        p_ruin = ruin_cnt / n_sims
        p_double = (final_brs >= bankroll_start * 2).mean()
        P(f"  Monte Carlo ({n_sims:,} sims × {n_bets} bets, Half Kelly capped):")
        P(f"    Median: {med:,.0f}€  |  5th: {p5:,.0f}€  |  95th: {p95:,.0f}€")
        P(f"    P(ruin): {p_ruin*100:.1f}%  |  P(double): {p_double*100:.1f}%")
        R(f"MC: Median={med:,.0f}€, P(ruin)={p_ruin*100:.1f}%, P(double)={p_double*100:.1f}%")

        # 6-month projection (~180 days)
        days_data = 7
        bets_per_day = best["N"] / days_data
        bets_6m = int(bets_per_day * 180)
        P(f"  6-month projection: ~{bets_6m} bets at {bets_per_day:.0f}/day")
        R(f"6-month: ~{bets_6m} bets")

    return all_results


# ═══════════════════════════════════════════════════════════════
# MODULE 10 — VISUALISATIONS
# ═══════════════════════════════════════════════════════════════
def module10(rdf, ddf, all_results, scan_df, fin):
    header("MODULE 10: VISUALISATIONS")

    # 1. Accuracy vs Threshold (dual Y)
    if len(scan_df) > 0:
        fig, ax1 = plt.subplots(figsize=FIGSIZE)
        ax2 = ax1.twinx()
        ax1.plot(scan_df["thr"], scan_df["acc"], "b-o", markersize=3, label="Accuracy %")
        ax2.plot(scan_df["thr"], scan_df["roi"], "r-s", markersize=3, label="ROI %")
        ax1.set_xlabel("Minimum Rising %")
        ax1.set_ylabel("Accuracy %", color="b")
        ax2.set_ylabel("ROI %", color="r")
        ax1.axhline(33.3, ls="--", color="grey", alpha=.5)
        ax2.axhline(0, ls="--", color="grey", alpha=.5)
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1+lines2, labels1+labels2, loc="upper left")
        ax1.set_title("Accuracy & ROI vs Rising Threshold")
        plt.tight_layout()
        plt.savefig(os.path.join(PLOTS_DIR, "01_accuracy_vs_threshold.png"), dpi=DPI)
        plt.close()
        P("  [1] accuracy_vs_threshold.png")

    # 2. Heatmap: odds bin × rising % bin → ROI
    rdf_h = rdf.copy()
    rdf_h["size_bin"] = pd.cut(rdf_h["chg_pct"],
                               bins=[0.5,2,5,8,12,20,200],
                               labels=["0.5-2%","2-5%","5-8%","8-12%","12-20%","20%+"],
                               include_lowest=True)
    hm = rdf_h.groupby(["odds_bin","size_bin"]).apply(
        lambda g: (g["hit"].mean() * g["close_odds"].mean() - 1)*100 if len(g) >= 5 else np.nan,
        include_groups=False).unstack(fill_value=np.nan)
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.heatmap(hm.astype(float), annot=True, fmt=".1f", cmap="RdYlGn", center=0,
                ax=ax, linewidths=.5)
    ax.set_title("ROI % — Odds Bin × Rising Size Bin")
    ax.set_ylabel("Closing Odds Bin"); ax.set_xlabel("Rising Size Bin")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "02_heatmap_roi.png"), dpi=DPI)
    plt.close()
    P("  [2] heatmap_roi.png")

    # 3. Equity curves top 5
    ranked = [(k, v) for k, v in all_results.items() if v and v["N"] > 0]
    ranked.sort(key=lambda x: x[1]["roi"], reverse=True)
    fig, ax = plt.subplots(figsize=FIGSIZE)
    for sid, r in ranked[:5]:
        ax.plot(r["equity"], label=f'{sid}: {r["label"]} (ROI={r["roi"]:+.1f}%)')
    ax.axhline(1000, ls="--", color="grey", alpha=.5)
    ax.set_xlabel("Bet #"); ax.set_ylabel("Bankroll (€)")
    ax.set_title("Equity Curves — Top 5 Rising Strategies")
    ax.legend(fontsize=8); plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "03_equity_curves.png"), dpi=DPI)
    plt.close()
    P("  [3] equity_curves.png")

    # 4. Quality score distribution + accuracy overlay
    fig, ax1 = plt.subplots(figsize=FIGSIZE)
    bins_q = np.arange(0, 105, 5)
    ax1.hist(rdf["quality"], bins=bins_q, color="steelblue", edgecolor="white", alpha=.7, label="Count")
    ax1.set_xlabel("Quality Score"); ax1.set_ylabel("Count")
    ax2 = ax1.twinx()
    # rolling accuracy by quality decile
    rdf_sorted = rdf.sort_values("quality")
    rdf_sorted["q_bin"] = pd.qcut(rdf_sorted["quality"], q=10, duplicates="drop")
    qa = rdf_sorted.groupby("q_bin", observed=True)["hit"].mean() * 100
    ax2.plot(range(len(qa)), qa.values, "ro-", markersize=6, label="Accuracy %")
    ax2.set_ylabel("Accuracy %", color="r")
    ax1.set_title("Quality Score Distribution & Accuracy")
    ax1.legend(loc="upper left"); ax2.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "04_quality_distribution.png"), dpi=DPI)
    plt.close()
    P("  [4] quality_distribution.png")

    # 5. Scatter: rising % vs hit probability (binned)
    rdf_sc = rdf.copy()
    rdf_sc["pct_bin"] = pd.cut(rdf_sc["chg_pct"], bins=20)
    sc = rdf_sc.groupby("pct_bin", observed=True).agg(
        avg_chg=("chg_pct","mean"), hit_rate=("hit","mean"), n=("hit","size")).reset_index()
    sc = sc[sc["n"] >= 5]
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.scatter(sc["avg_chg"], sc["hit_rate"]*100, s=sc["n"]*3, alpha=.7)
    ax.set_xlabel("Average Rising %"); ax.set_ylabel("Hit Rate %")
    ax.axhline(33.3, ls="--", color="red", alpha=.5, label="Random 33.3%")
    ax.set_title("Rising % vs Actual Hit Rate"); ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "05_scatter_rise_vs_hit.png"), dpi=DPI)
    plt.close()
    P("  [5] scatter_rise_vs_hit.png")

    # 6. Box plot ROI by league (top 15)
    rdf_lg = rdf.copy()
    rdf_lg["return"] = np.where(rdf_lg["hit"]==1, rdf_lg["close_odds"]-1, -1.0)
    lg_counts = rdf_lg["league"].value_counts()
    top_lg = lg_counts[lg_counts >= 10].index[:15]
    fig, ax = plt.subplots(figsize=(14,7))
    rdf_lg[rdf_lg["league"].isin(top_lg)].boxplot(column="return", by="league", ax=ax, rot=45)
    ax.axhline(0, ls="--", color="red", alpha=.5)
    ax.set_title("Return Distribution by League (top 15)")
    ax.set_ylabel("Return (flat stake)")
    plt.suptitle(""); plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "06_boxplot_league_roi.png"), dpi=DPI)
    plt.close()
    P("  [6] boxplot_league_roi.png")

    # 7. Timeline: average cumulative rise profile (placeholder with late_conc bins)
    fig, ax = plt.subplots(figsize=FIGSIZE)
    for lb, color in [("DRIFT_UP","blue"),("STEAM_UP","red"),
                      ("LATE_SPIKE_UP","orange"),("BOUNCE_UP","green")]:
        g = rdf[rdf["rising_type"] == lb]
        if len(g) < 5: continue
        # simulate a stylised profile based on late_conc
        lc_mean = g["late_conc"].mean()
        chg_mean = g["chg_pct"].mean()
        x = np.linspace(0, 1, 50)
        # if late-concentrated, curve rises mainly at end
        y = chg_mean * x ** (1 + 2*lc_mean)
        ax.plot(x * 100, y, label=f"{lb} (N={len(g)})", color=color, linewidth=2)
    ax.set_xlabel("% of Time to KO Elapsed"); ax.set_ylabel("Cumulative Rise (%)")
    ax.set_title("Stylised Rising Profile by Type"); ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "07_rising_profile.png"), dpi=DPI)
    plt.close()
    P("  [7] rising_profile.png")

    # 8. Confusion matrix: quality tier vs hit
    fig, ax = plt.subplots(figsize=(8,6))
    rdf_cm = rdf.copy()
    rdf_cm["q_tier"] = np.where(rdf_cm["quality"]>=70, "HIGH",
                       np.where(rdf_cm["quality"]>=50, "MED", "LOW"))
    cm_data = pd.crosstab(rdf_cm["q_tier"], rdf_cm["hit"], margins=True)
    sns.heatmap(cm_data, annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set_title("Quality Tier vs Actual Hit"); ax.set_xlabel("Hit (0/1)")
    ax.set_ylabel("Quality Tier")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "08_quality_confusion.png"), dpi=DPI)
    plt.close()
    P("  [8] quality_confusion.png")

    # 9. Drawdown for best strategy
    if ranked:
        best_sid, best_r = ranked[0]
        eq = best_r["equity"]
        peak = np.maximum.accumulate(eq)
        dd = (peak - eq) / np.where(peak > 0, peak, 1) * 100
        fig, ax = plt.subplots(figsize=FIGSIZE)
        ax.fill_between(range(len(dd)), dd, color="red", alpha=.3)
        ax.plot(dd, "r-", linewidth=1)
        ax.set_xlabel("Bet #"); ax.set_ylabel("Drawdown %")
        ax.set_title(f"Drawdown — {best_sid}: {best_r['label']}")
        plt.tight_layout()
        plt.savefig(os.path.join(PLOTS_DIR, "09_drawdown.png"), dpi=DPI)
        plt.close()
        P("  [9] drawdown.png")

    # 10. Monte Carlo distribution (re-run small for plot)
    if ranked:
        best_sid, best_r = ranked[0]
        np.random.seed(42)
        wr = best_r["acc"]; odds_a = best_r["bets_df"]["odds"].values
        frac = min(max(0, ((best_r["avg_odds"]-1)*wr-(1-wr))/(best_r["avg_odds"]-1)/2), 0.10)
        fbrs = []
        for _ in range(3000):
            br = 1000.0; pk = 1000.0
            for _ in range(500):
                if br < 1: br = 0; break
                dd0 = (pk-br)/pk if pk > 0 else 0
                f0 = frac if dd0 < 0.15 else frac/4
                s0 = br * max(0, min(f0, 0.10))
                o0 = np.random.choice(odds_a)
                if np.random.random() < wr: br += s0*(o0-1)
                else: br -= s0
                pk = max(pk, br)
            fbrs.append(br)
        fig, ax = plt.subplots(figsize=FIGSIZE)
        ax.hist(fbrs, bins=60, color="steelblue", edgecolor="white", alpha=.8)
        ax.axvline(1000, color="red", ls="--", label="Start")
        ax.axvline(np.median(fbrs), color="green", ls="-", label=f"Median={np.median(fbrs):.0f}€")
        ax.set_xlabel("Final Bankroll (€)"); ax.set_ylabel("Count")
        ax.set_title(f"Monte Carlo — {best_sid}: {best_r['label']}")
        ax.legend(); plt.tight_layout()
        plt.savefig(os.path.join(PLOTS_DIR, "10_monte_carlo.png"), dpi=DPI)
        plt.close()
        P("  [10] monte_carlo.png")

    # 11. Bar chart: rising type × accuracy
    rt_acc = rdf.groupby("rising_type").agg(N=("hit","size"), Acc=("hit","mean")).reset_index()
    rt_acc = rt_acc[rt_acc["N"] >= 5].sort_values("Acc", ascending=False)
    fig, ax = plt.subplots(figsize=(12,6))
    bars = ax.bar(rt_acc["rising_type"], rt_acc["Acc"]*100,
                  color=sns.color_palette("husl", len(rt_acc)))
    ax.axhline(33.3, ls="--", color="red", alpha=.5)
    for b, (_, row) in zip(bars, rt_acc.iterrows()):
        ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.5,
                f'{row["Acc"]*100:.1f}%\n(N={row["N"]})', ha="center", fontsize=8)
    ax.set_ylabel("Accuracy %"); ax.set_title("Accuracy by Rising Type")
    plt.xticks(rotation=30, ha="right"); plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "11_type_accuracy.png"), dpi=DPI)
    plt.close()
    P("  [11] type_accuracy.png")

    # 12. Heatmap: day-of-week × top-10 league → rising frequency
    rdf_hw = rdf.copy()
    rdf_hw["dow"] = rdf_hw["match_date"].dt.day_name()
    dow_order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
    top10 = rdf_hw["league"].value_counts().head(10).index
    hm2 = rdf_hw[rdf_hw["league"].isin(top10)].pivot_table(
        index="league", columns="dow", values="hit", aggfunc="count", fill_value=0)
    hm2 = hm2.reindex(columns=[d for d in dow_order if d in hm2.columns])
    fig, ax = plt.subplots(figsize=(12,7))
    sns.heatmap(hm2, annot=True, fmt="d", cmap="YlOrRd", ax=ax)
    ax.set_title("Rising Frequency: Day of Week × League (top 10)")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "12_dow_league_heatmap.png"), dpi=DPI)
    plt.close()
    P("  [12] dow_league_heatmap.png")

    P("  Module 10 complete — 12 plots saved")


# ═══════════════════════════════════════════════════════════════
# MODULE 11 — REAL-TIME RISING ODDS SCANNER
# ═══════════════════════════════════════════════════════════════
def module11(match_df, fin, master, league_roi_map, gbm_model, feature_cols, le):
    header("MODULE 11: REAL-TIME RISING ODDS SCANNER")

    # For upcoming (non-finished) matches, compute current rise vs opening
    upcoming = match_df[match_df["status"] != "finished"].copy()
    if len(upcoming) == 0:
        P("  No upcoming matches — running scanner on recent finished (demo)")
        R("No upcoming — demo mode")
        upcoming = fin.tail(200).copy()

    alerts = []
    for _, row in upcoming.iterrows():
        mid = row.get("match_id", "")
        for suffix, out_label in [("1","1"),("x","X"),("2","2")]:
            cp = row.get(f"change_pct_{suffix}", 0) or 0
            if cp <= 0.5: continue
            open_o = row.get(f"open_{suffix}", np.nan)
            close_o = row.get(f"close_{suffix}", np.nan)
            try:
                open_o = float(open_o); close_o = float(close_o)
            except Exception:
                continue
            if pd.isna(close_o) or close_o <= 1: continue

            # type
            rtype = classify_rising_type(row, suffix)
            # quality score  (need medians)
            qual = compute_quality_score(row, suffix, league_roi_map,
                                         med_speed=0.5, med_counter=3.0)
            tier = "HIGH" if qual >= 70 else ("MEDIUM" if qual >= 50 else "LOW")

            # GBM prediction
            gbm_agrees = False
            if gbm_model is not None and feature_cols:
                try:
                    fv = np.array([float(row.get(c, 0) or 0) for c in feature_cols]).reshape(1, -1)
                    fv = np.nan_to_num(fv)
                    pred_class = le.inverse_transform(gbm_model.predict(fv))[0]
                    gbm_agrees = (pred_class == out_label)
                except Exception:
                    pass

            # league ROI
            lg = row.get("league", "")
            lg_roi = league_roi_map.get(lg, 0)

            # Kelly
            wr_est = 0.35 + qual/100 * 0.3  # rough estimate
            b = close_o - 1
            kelly = max(0, (b*wr_est - (1-wr_est)) / b / 2) * 100 if b > 0 else 0

            alerts.append({
                "match_id": mid,
                "home": row.get("home",""), "away": row.get("away",""),
                "league": lg,
                "outcome": out_label, "suffix": suffix,
                "open_odds": open_o, "close_odds": close_o,
                "change_pct": cp, "rising_type": rtype,
                "quality": qual, "tier": tier,
                "gbm_agrees": gbm_agrees,
                "league_roi": lg_roi,
                "kelly_pct": kelly,
            })

    if not alerts:
        P("  No rising odds detected")
        R("No alerts")
        return

    adf = pd.DataFrame(alerts).sort_values("quality", ascending=False)

    # Format scanner output
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = [f"RISING ODDS ALERTS — {now}",
             "═" * 65]
    for i, (_, a) in enumerate(adf.head(25).iterrows(), 1):
        warn = " ⚠️" if a["tier"] == "LOW" else ""
        lines.append(
            f'#{i:>2}  [SCORE: {a["quality"]:>2}] {a["home"]} vs {a["away"]} '
            f'| odds_{a["outcome"]} RISING {a["open_odds"]:.2f}→{a["close_odds"]:.2f} '
            f'(+{a["change_pct"]:.1f}%)')
        lines.append(
            f'     Type: {a["rising_type"]} | Quality: {a["tier"]}{warn} '
            f'| GBM agrees: {"YES" if a["gbm_agrees"] else "NO"} '
            f'| League ROI: {a["league_roi"]:+.1f}%')
        lines.append(
            f'     Suggested: Back {a["outcome"]} @ {a["close_odds"]:.2f} '
            f'| Kelly: {a["kelly_pct"]:.1f}% bankroll')
        lines.append("")

    alert_text = "\n".join(lines)
    alert_path = os.path.join(ALERTS_DIR, f"alerts_{datetime.now().strftime('%Y%m%d_%H%M')}.txt")
    with open(alert_path, "w", encoding="utf-8") as f:
        f.write(alert_text)
    P(alert_text[:3000])
    R(f"Alerts saved: {alert_path}")
    P(f"  Alerts saved: {alert_path}")

    adf.to_csv(os.path.join(DATA_OUT, "scanner_output.csv"), index=False)
    P("  scanner_output.csv saved")


# ═══════════════════════════════════════════════════════════════
# MODULE 12 — EXECUTIVE SUMMARY
# ═══════════════════════════════════════════════════════════════
def module12(ddf, rdf, all_results, scan_df, league_roi_map, mc_data=None):
    header("MODULE 12: EXECUTIVE SUMMARY")

    R("\n" + "═" * 70)
    R("EXECUTIVE SUMMARY — Rising Odds Contrarian Value Strategy")
    R("═" * 70)

    # 1. Is the hypothesis correct?
    sub("1. Je li hipoteza točna?")
    for d in ("RISING","FALLING","STABLE"):
        g = ddf[ddf["direction"] == d]
        if len(g) == 0: continue
        acc = g["hit"].mean()*100
        ao  = g["close_odds"].mean()
        roi = (g["hit"].mean()*ao - 1)*100
        P(f"  {d:10s}: Acc={acc:.1f}%, AvgOdds={ao:.2f}, ROI={roi:+.1f}%")
        R(f"  {d}: Acc={acc:.1f}%, ROI={roi:+.1f}%")

    rising_acc = ddf[ddf["direction"]=="RISING"]["hit"].mean()*100
    falling_acc = ddf[ddf["direction"]=="FALLING"]["hit"].mean()*100
    verdict = "DA ✓" if rising_acc > falling_acc else "NE ✗"
    P(f"\n  Hipoteza (Rising > Falling accuracy): {verdict}")
    P(f"  Rising {rising_acc:.1f}% vs Falling {falling_acc:.1f}% (razlika: {rising_acc-falling_acc:+.1f}pp)")
    R(f"Hipoteza: {verdict} — Rising {rising_acc:.1f}% vs Falling {falling_acc:.1f}%")

    # 2. Edge size
    sub("2. Koliki je edge?")
    n_r = len(rdf); w_r = rdf["hit"].sum()
    acc_r = w_r / n_r if n_r else 0
    ao_r = rdf["close_odds"].mean()
    ev_r = acc_r * ao_r - 1
    ci_lo, ci_hi = wilson_ci(w_r, n_r)
    pv = binom_pval(w_r, n_r)
    P(f"  Overall RISING: EV={ev_r:+.4f}, ROI={ev_r*100:+.1f}%")
    P(f"  95% CI for accuracy: [{ci_lo*100:.1f}%, {ci_hi*100:.1f}%]")
    P(f"  p-value vs 33.3%: {pv:.4f}" if pv >= 0.0001 else f"  p-value vs 33.3%: <0.0001")
    R(f"EV={ev_r:+.4f}, ROI={ev_r*100:+.1f}%, CI=[{ci_lo*100:.1f},{ci_hi*100:.1f}], p={pv:.4f}")

    # 3. Best rising type
    sub("3. Najprofitabilniji tip dizanja?")
    type_stats = rdf.groupby("rising_type").apply(
        lambda g: pd.Series({"N": len(g), "acc": g["hit"].mean(),
                             "roi": (g["hit"].mean()*g["close_odds"].mean()-1)*100}),
        include_groups=False)
    type_stats = type_stats[type_stats["N"] >= 10].sort_values("roi", ascending=False)
    if len(type_stats) > 0:
        best_type = type_stats.index[0]
        P(f"  Best type: {best_type} (ROI={type_stats.iloc[0]['roi']:+.1f}%, N={int(type_stats.iloc[0]['N'])})")
        R(f"Best type: {best_type}")
        P(type_stats.to_string())

    # 4. Sweet spot
    sub("4. Sweet spot?")
    if len(scan_df) > 0:
        elig = scan_df[scan_df["N"] >= MIN_N]
        if len(elig) > 0:
            best = elig.loc[elig["roi"].idxmax()]
            P(f"  Optimal threshold: ≥{best['thr']:.1f}% rise, ROI={best['roi']:+.1f}%, N={int(best['N'])}")
            R(f"Sweet spot: ≥{best['thr']:.1f}% rise")
    # Odds sweet spot
    obs = rdf.groupby("odds_bin").apply(
        lambda g: (g["hit"].mean()*g["close_odds"].mean()-1)*100 if len(g) >= MIN_N else np.nan,
        include_groups=False)
    obs = obs.dropna()
    if len(obs) > 0:
        best_ob = obs.idxmax()
        P(f"  Best odds range: {best_ob} (ROI={obs[best_ob]:+.1f}%)")
        R(f"Best odds bin: {best_ob}")

    # 5. Good vs bad rise
    sub("5. Dobro vs loše dizanje?")
    for tag, mask in [("HIGH (≥70)", rdf["quality"]>=70),
                      ("MEDIUM", rdf["quality"].between(50,69)),
                      ("LOW (<50)", rdf["quality"]<50)]:
        g = rdf[mask]
        if len(g) < 5: continue
        acc = g["hit"].mean()*100; ao = g["close_odds"].mean()
        P(f"  {tag:18s}: Acc={acc:.1f}%, ROI={(g['hit'].mean()*ao-1)*100:+.1f}%, N={len(g)}")
        R(f"  {tag}: Acc={acc:.1f}%")

    # 6. Best strategy
    sub("6. Najbolja strategija?")
    ranked = [(k, v) for k, v in all_results.items() if v and v["N"] > 0]
    ranked.sort(key=lambda x: x[1]["roi"], reverse=True)
    if ranked:
        bs, br = ranked[0]
        P(f"  Best: {bs} — {br['label']}")
        P(f"    N={br['N']}, Acc={br['acc']*100:.1f}%, ROI={br['roi']:+.1f}%, "
          f"Sharpe={br['sharpe']:.2f}, MaxDD={br['md']:.1f}%")
        R(f"Best strategy: {bs} — ROI={br['roi']:+.1f}%")

    # 7. Realistic earnings
    sub("7. Realistična zarada (6 mj)?")
    if ranked:
        bs, br = ranked[0]
        days_data = 7
        bets_day = br["N"] / days_data
        bets_6m  = bets_day * 180
        flat_profit_per_bet = 1000 * 0.02 * br["ev"]
        total_6m = flat_profit_per_bet * bets_6m
        P(f"  Sa {bets_day:.0f} oklada/dan × 180 dana = {bets_6m:.0f} oklada")
        P(f"  Flat 2% od 1000€:  {flat_profit_per_bet:+.2f}€/oklada × {bets_6m:.0f} = {total_6m:+,.0f}€")
        R(f"6-month projection: {total_6m:+,.0f}€ (flat 2%)")

    # 8. Dangers
    sub("8. Opasnosti")
    warnings_list = []
    if n_r < 500:
        warnings_list.append(f"Mali uzorak: samo {n_r} rising oklada — rezultati mogu biti nestabilni")
    if pv > 0.05:
        warnings_list.append("p-value > 0.05 — rezultat NIJE statistički značajan")
    if ranked and ranked[0][1]["md"] > 30:
        warnings_list.append(f"Visok max drawdown: {ranked[0][1]['md']:.1f}%")
    warnings_list.append("Overfitting rizik: parametri optimizirani na istom datasetu")
    warnings_list.append("Nema out-of-sample validacije na potpuno novim podacima")
    warnings_list.append("Bookmaker margins + spreads smanjuju realni ROI")
    for w in warnings_list:
        P(f"  ⚠ {w}")
        R(f"  ⚠ {w}")

    # 9. Action plan
    sub("9. Akcijski plan")
    plan = [
        "1. Paper trade strategiju R2 (Quality≥70) minimalno 30 dana",
        "2. Pratiti rolling accuracy svaki tjedan — cilj >35%",
        "3. Ako ROI ostane pozitivan nakon 200+ oklada → počni s Quarter Kelly",
        "4. Dodati real-time scanner u scraping pipeline (Module 11)",
        "5. Svaka 2 tjedna re-evaluirati quality score parametre",
        "6. Izbjegavati egzotične lige (League count < 30)",
        "7. Max 5 oklada dnevno, max 10% bankrolla ukupno izloženo",
        "8. Ako drawdown > 20% → STOP, pauza 7 dana, analiza",
    ]
    for p in plan:
        P(f"  {p}")
        R(p)

    P("\n  Module 12 complete.")


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════
def main():
    t0 = datetime.now()
    header("RISING ODDS — Contrarian Value Strategy")
    P(f"  Started: {t0:%Y-%m-%d %H:%M:%S}")
    R(f"Started: {t0:%Y-%m-%d %H:%M:%S}")

    # ── Data loading ──
    match_df = load_match_df()
    fin = get_finished(match_df)
    P(f"  Finished with outcome: {len(fin)}")
    master = load_master()

    # ── Enrich ──
    fin = enrich_finished(fin, master)
    gc.collect()

    # ── Build analytical DataFrames ──
    ddf = build_direction_df(fin)   # all directions
    rdf = build_rising_df(fin)      # rising only
    P(f"  Direction DF: {len(ddf):,} rows  |  Rising DF: {len(rdf):,} rows")
    R(f"Direction rows: {len(ddf):,}  |  Rising rows: {len(rdf):,}")

    # ── Compute quality scores (needs league ROI from module 6) ──
    # Quick pre-pass for league ROI
    lg_pre = rdf.groupby("league").apply(
        lambda g: (g["hit"].mean()*g["close_odds"].mean()-1)*100 if len(g)>=10 else 0.0,
        include_groups=False)
    league_roi_map = lg_pre.to_dict()

    med_speed = (rdf["chg_pct"] / rdf.get("n_snapshots", pd.Series(1, index=rdf.index)).replace(0,1)).median()
    opp_map = {"1":"2","2":"1","x":"1","X":"1"}
    counter_vals = []
    for _, r in rdf.iterrows():
        s = r["outcome"].lower() if r["outcome"] != "X" else "x"
        opp = opp_map.get(s, "2")
        counter_vals.append(abs(r.get(f"change_pct_{opp}", 0) or 0))
    med_counter = np.median(counter_vals) if counter_vals else 3.0

    quals = []
    for _, r in rdf.iterrows():
        s = r["outcome"].lower() if r["outcome"] != "X" else "x"
        quals.append(compute_quality_score(r, s, league_roi_map, med_speed, med_counter))
    rdf["quality"] = quals
    P(f"  Quality scores computed: mean={np.mean(quals):.1f}, median={np.median(quals):.0f}")

    # ── MODULE 1 ──
    ctrl = module1(fin, ddf)

    # ── MODULE 2 ──
    type_df = module2(rdf)

    # ── MODULE 3 ──
    scan_df = module3(rdf)

    # ── MODULE 4 ──
    timing_df = module4(rdf)

    # ── MODULE 5 ──
    side_df = module5(fin, rdf)

    # ── MODULE 6 ──
    league_roi_map = module6(rdf)  # updated map

    # ── MODULE 7 ──
    quality_df = module7(rdf)

    # ── MODULE 8 ──
    combos = module8(rdf, fin)

    # ── MODULE 9 ──
    all_results = module9(fin, rdf)

    # ── MODULE 10 ──
    module10(rdf, ddf, all_results, scan_df, fin)

    # ── Train a quick GBM for the scanner (Module 11) ──
    sub("Training GBM for scanner …")
    feature_cols = [
        "change_pct_1","change_pct_x","change_pct_2",
        "volatility_1","volatility_x","volatility_2",
        "n_changes_1","n_changes_x","n_changes_2",
        "n_direction_changes_1","n_direction_changes_x","n_direction_changes_2",
        "impl_prob_close_1","impl_prob_close_x","impl_prob_close_2",
        "overround_close",
    ]
    feature_cols = [c for c in feature_cols if c in fin.columns]
    gbm_model = None; le = None
    if feature_cols and len(fin) > 200:
        le = LabelEncoder()
        fin_m = fin[fin["actual_outcome"].notna()].copy()
        fin_m["target"] = le.fit_transform(fin_m["actual_outcome"])
        X = fin_m[feature_cols].replace([np.inf,-np.inf], np.nan).fillna(0).values
        y = fin_m["target"].values
        gbm_model = GradientBoostingClassifier(
            n_estimators=100, max_depth=3, learning_rate=0.1,
            subsample=0.8, random_state=42)
        gbm_model.fit(X, y)
        P(f"  GBM trained on {len(X)} samples, {len(feature_cols)} features")

    # ── MODULE 11 ──
    module11(match_df, fin, master, league_roi_map, gbm_model, feature_cols, le)

    # ── MODULE 12 ──
    module12(ddf, rdf, all_results, scan_df, league_roi_map)

    # ── Save report & data ──
    report_path = os.path.join(OUT_ROOT, "rising_odds_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(rpt))
    P(f"\n  Report saved: {report_path}")

    rdf.to_csv(os.path.join(DATA_OUT, "rising_odds_detail.csv"), index=False)
    P(f"  rising_odds_detail.csv saved ({len(rdf)} rows)")

    if len(scan_df) > 0:
        scan_df.to_csv(os.path.join(DATA_OUT, "threshold_scan.csv"), index=False)
        P("  threshold_scan.csv saved")

    t1 = datetime.now()
    P(f"\n  Completed: {t1:%Y-%m-%d %H:%M:%S}  |  Duration: {t1-t0}")
    P(f"  Plots:  {PLOTS_DIR}")
    P(f"  Data:   {DATA_OUT}")
    P(f"  Alerts: {ALERTS_DIR}")


if __name__ == "__main__":
    main()
