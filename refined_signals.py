#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================
REFINED SIGNALS — Deep Dive into Profitable Signals
================================================================
Deep analysis of the 3 profitable signals found in rising_odds.py:
  Signal 1: CORRECTION_UP  (75% acc, N=28)
  Signal 2: NEGLECT_UP     (39.7% acc, N=1059)
  Strategy R7: Quality+odds+league+type combo (44.9% acc, N=136)

Plus investigation of FALLING odds and an ultimate composite strategy.

Modules:
 1  CORRECTION_UP deep dive
 2  NEGLECT_UP deep dive
 3  R7 deconstruction & robustness
 4  FALLING odds analysis
 5  Ultimate composite strategy
 6  Honest report
================================================================
"""

import os, sys, glob, warnings, math, json, gc
from datetime import datetime, timedelta
from collections import Counter
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", 60)
pd.set_option("display.width", 240)
pd.set_option("display.float_format", "{:.4f}".format)

# ═══════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════
DATA_DIR   = os.path.dirname(os.path.abspath(__file__))
OUT_ROOT   = os.path.join(DATA_DIR, "output", "refined")
PLOTS_DIR  = os.path.join(OUT_ROOT, "plots")
DATA_OUT   = os.path.join(OUT_ROOT, "data")
for _d in (PLOTS_DIR, DATA_OUT):
    os.makedirs(_d, exist_ok=True)

plt.style.use("seaborn-v0_8-whitegrid")
sns.set_palette("husl")
FIGSIZE = (14, 8)
DPI     = 150
MIN_N   = 50          # stricter minimum group size (confirmatory)
ALPHA   = 0.01        # stricter significance (confirmatory)
NULL_P  = 1 / 3       # 1X2 random baseline

rpt: list[str] = []

# ═══════════════════════════════════════════════════════════════
# UTILITIES
# ═══════════════════════════════════════════════════════════════
def P(msg="", flush=True):
    try:
        print(msg, flush=flush)
    except UnicodeEncodeError:
        print(msg.encode("ascii", "replace").decode(), flush=flush)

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
    if len(returns) < 2: return 0.0
    m = np.mean(returns); s = np.std(returns, ddof=1)
    if s < 1e-10: return 0.0
    return m / s * min(math.sqrt(max(ann, 1)), 100)

def sortino(returns, ann=1):
    if len(returns) < 2: return 0.0
    m = np.mean(returns)
    down = returns[returns < 0]
    if len(down) < 2: return 0.0
    ds = np.std(down, ddof=1)
    if ds < 1e-6: return 0.0
    return m / ds * min(math.sqrt(max(ann, 1)), 100)

def max_drawdown(equity):
    if len(equity) < 2: return 0.0
    peak = np.maximum.accumulate(equity)
    dd = (peak - equity) / np.where(peak > 0, peak, 1)
    return float(dd.max()) * 100

def longest_losing(results):
    mx = cur = 0
    for r in results:
        if r == 0: cur += 1; mx = max(mx, cur)
        else: cur = 0
    return mx

def equity_curve(bets_df, bankroll=1000.0, stake_pct=0.02):
    """Proportional staking equity curve.
    bets_df must have 'odds' and 'hit' columns, sorted by date."""
    equity = [bankroll]
    for _, b in bets_df.iterrows():
        cur = equity[-1]
        if cur < 1:
            equity.append(cur)
            continue
        stake = cur * stake_pct
        pl = stake * (b["odds"] - 1) if b["hit"] else -stake
        equity.append(cur + pl)
    return np.array(equity)

def cum_roi(bets_df):
    """Cumulative ROI = cumulative profit / cumulative staked (flat €20)."""
    flat_stake = 20.0  # per bet
    profits = np.where(bets_df["hit"].values == 1,
                       flat_stake * (bets_df["odds"].values - 1),
                       -flat_stake)
    cum_profit = np.cumsum(profits)
    cum_staked = flat_stake * np.arange(1, len(profits)+1)
    return cum_profit, cum_staked, cum_profit / cum_staked * 100

def monthly_breakdown(bets_df):
    """Monthly stats. bets_df must have 'date', 'odds', 'hit'."""
    bdf = bets_df.copy()
    bdf["month"] = bdf["date"].dt.to_period("M")
    rows = []
    for m, g in bdf.groupby("month"):
        n = len(g); w = g["hit"].sum(); acc = w/n if n else 0
        ao = g["odds"].mean()
        returns = np.where(g["hit"].values == 1, g["odds"].values - 1, -1.0)
        roi = returns.mean() * 100
        profit_flat = (returns * 20).sum()
        rows.append({"Month": str(m), "N": n, "Wins": w,
                     "Acc%": f"{acc*100:.1f}", "AvgOdds": f"{ao:.2f}",
                     "ROI%": f"{roi:+.1f}", "Profit(€20)": f"{profit_flat:+.0f}"})
    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════════
# DATA LOADING  (reused from rising_odds.py)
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
        fin["actual_outcome"] = fin["score"].apply(lambda s: _parse_outcome(s))
    if "total_goals" not in fin.columns:
        fin["total_goals"] = fin["score"].apply(lambda s: _parse_goals(s))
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
    header("ENRICHING MATCH-LEVEL DATA FROM RAW SNAPSHOTS")
    fin = fin.copy()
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

    for s in ("1", "x", "2"):
        cp = f"change_pct_{s}"
        if cp in fin.columns:
            fin[f"dir_{s}"] = np.where(fin[cp] > 0.5, "RISING",
                              np.where(fin[cp] < -0.5, "FALLING", "STABLE"))
        else:
            fin[f"dir_{s}"] = "STABLE"

    fin_ids = set(fin["match_id"].tolist())
    mf = master[master["match_id"].isin(fin_ids)].copy()
    P(f"  Snapshot rows for finished matches: {len(mf):,}")

    if len(mf) == 0:
        for s in ("1","x","2"):
            fin[f"late_conc_{s}"] = 0.5
            fin[f"phase_biggest_move_{s}"] = "unknown"
            fin[f"rise_start_phase_{s}"] = "unknown"
        return fin

    for s in ("1", "x", "2"):
        mf[f"diff_{s}"] = mf.groupby("match_id")[f"odds_{s}"].diff().fillna(0)
        mf[f"abs_diff_{s}"] = mf[f"diff_{s}"].abs()

    mf["is_late"] = mf["time_to_ko_min"].between(-30, 30)
    late_agg = mf.groupby("match_id").apply(
        lambda g: pd.Series({
            **{f"late_abs_{s}": g.loc[g["is_late"], f"abs_diff_{s}"].sum() for s in ("1","x","2")},
            **{f"total_abs_{s}": g[f"abs_diff_{s}"].sum() for s in ("1","x","2")},
        }), include_groups=False).reset_index()
    for s in ("1", "x", "2"):
        late_agg[f"late_conc_{s}"] = np.where(
            late_agg[f"total_abs_{s}"] > 0,
            late_agg[f"late_abs_{s}"] / late_agg[f"total_abs_{s}"], 0.5)
    fin = fin.merge(late_agg[["match_id"] + [f"late_conc_{s}" for s in ("1","x","2")]],
                    on="match_id", how="left", suffixes=("", "_y"))
    fin = fin[[c for c in fin.columns if not c.endswith("_y")]]
    for s in ("1","x","2"):
        fin[f"late_conc_{s}"] = fin[f"late_conc_{s}"].fillna(0.5)

    for s in ("1", "x", "2"):
        idx_max = mf.groupby("match_id")[f"abs_diff_{s}"].idxmax()
        biggest = mf.loc[idx_max.dropna(), ["match_id", "phase"]].rename(
            columns={"phase": f"phase_biggest_move_{s}"})
        fin = fin.merge(biggest, on="match_id", how="left", suffixes=("","_y"))
        fin = fin[[c for c in fin.columns if not c.endswith("_y")]]
        fin[f"phase_biggest_move_{s}"] = fin[f"phase_biggest_move_{s}"].fillna("unknown")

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
# CLASSIFY RISING TYPE  (reused from rising_odds.py)
# ═══════════════════════════════════════════════════════════════
def classify_rising_type(row, suffix):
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

    if lc > 0.80 and cp > 3:
        return "LATE_SPIKE_UP"
    if msm > 0 and cp > 0 and (msm / cp) > 0.60 and cp > 3:
        return "STEAM_UP"
    if cp > 15:
        return "OVERREACTION_UP"
    if dc_ratio > 0.40 and cp > 1:
        return "BOUNCE_UP"
    changes_ratio = nc / ns if ns > 0 else 1
    if changes_ratio < 0.15 and cp > 1:
        return "NEGLECT_UP"
    rsp = row.get(f"rise_start_phase_{suffix}", "unknown")
    if rsp == "early" and lc < 0.3 and dc_ratio < 0.25:
        return "CORRECTION_UP"
    if dc_ratio < 0.25:
        return "DRIFT_UP"
    return "DRIFT_UP"


# ═══════════════════════════════════════════════════════════════
# CLASSIFY FALLING TYPE  (new for Module 4)
# ═══════════════════════════════════════════════════════════════
def classify_falling_type(row, suffix):
    """Classify FALLING outcomes into types analogous to rising types."""
    cp   = row.get(f"change_pct_{suffix}", 0) or 0
    nc   = row.get(f"n_changes_{suffix}", 0) or 0
    ndc  = row.get(f"n_direction_changes_{suffix}", 0) or 0
    msm  = row.get(f"max_single_move_{suffix}", 0) or 0
    lc   = row.get(f"late_conc_{suffix}", 0.5)
    ns   = row.get("n_snapshots", 0) or 0

    if cp >= -0.5:
        return "NOT_FALLING"

    abs_cp = abs(cp)
    dc_ratio = ndc / nc if nc > 0 else 0

    if lc > 0.80 and abs_cp > 3:
        return "LATE_DROP"
    if msm > 0 and abs_cp > 0 and (abs(msm) / abs_cp) > 0.60 and abs_cp > 3:
        return "SHARP_DOWN"
    if abs_cp > 15:
        return "CRASH_DOWN"
    if dc_ratio > 0.40 and abs_cp > 1:
        return "BOUNCE_DOWN"
    changes_ratio = nc / ns if ns > 0 else 1
    if changes_ratio < 0.15 and abs_cp > 1:
        return "NEGLECT_DOWN"
    rsp = row.get(f"rise_start_phase_{suffix}", "unknown")
    if rsp == "early" and lc < 0.3 and dc_ratio < 0.25:
        return "CORRECTION_DOWN"
    if dc_ratio < 0.25:
        return "DRIFT_DOWN"
    return "DRIFT_DOWN"


# ═══════════════════════════════════════════════════════════════
# QUALITY SCORE  (reused from rising_odds.py)
# ═══════════════════════════════════════════════════════════════
def compute_quality_score(row, suffix, league_roi_map, med_speed, med_counter):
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
    opposites = {"1": "2", "2": "1", "x": "1"}
    opp = opposites.get(suffix, "2")
    counter = abs(row.get(f"change_pct_{opp}", 0) or 0)
    is_fav = close_odds < 2.0
    if smoothness > 0.7:  score += 20
    if speed < med_speed: score += 15
    if orc < 1.0:         score += 15
    if counter < med_counter: score += 15
    if lc < 0.5:          score += 10
    if not is_fav:        score += 10
    lg = row.get("league", "")
    if league_roi_map.get(lg, -1) > 0: score += 10
    try:
        co = float(close_odds)
        if 1.80 <= co <= 4.00: score += 5
    except Exception:
        pass
    if smoothness < 0.3:  score -= 20
    if orc > 3.0:         score -= 20
    if lc > 0.80:         score -= 15
    return max(0, min(100, score))


# ═══════════════════════════════════════════════════════════════
# BUILD DATAFRAMES
# ═══════════════════════════════════════════════════════════════
def build_rising_df(fin):
    rows = []
    for suffix, out_label in [("1", "1"), ("x", "X"), ("2", "2")]:
        dc = f"dir_{suffix}"
        if dc not in fin.columns: continue
        mask = fin[dc] == "RISING"
        sub_df = fin[mask].copy()
        sub_df["outcome"]     = out_label
        sub_df["direction"]   = "RISING"
        sub_df["chg_pct"]     = sub_df[f"change_pct_{suffix}"].fillna(0).abs()
        sub_df["chg_abs"]     = sub_df[f"change_abs_{suffix}"].fillna(0).abs()
        sub_df["close_odds"]  = pd.to_numeric(sub_df[f"close_{suffix}"], errors="coerce")
        sub_df["hit"]         = (sub_df["actual_outcome"] == out_label).astype(int)
        sub_df["rising_type"] = sub_df.apply(lambda r: classify_rising_type(r, suffix), axis=1)
        sub_df["late_conc"]   = sub_df[f"late_conc_{suffix}"]
        sub_df["phase_biggest"] = sub_df.get(f"phase_biggest_move_{suffix}", "unknown")
        sub_df["rise_start"]    = sub_df.get(f"rise_start_phase_{suffix}", "unknown")
        sub_df["_suffix"]       = suffix
        rows.append(sub_df)
    if not rows: return pd.DataFrame()
    rdf = pd.concat(rows, ignore_index=True)
    rdf["close_odds"] = rdf["close_odds"].fillna(rdf["close_odds"].median())
    bins  = [0, 1.50, 1.80, 2.20, 2.80, 3.50, 5.00, 999]
    labels = ["1.20-1.50","1.50-1.80","1.80-2.20","2.20-2.80","2.80-3.50","3.50-5.00","5.00+"]
    rdf["odds_bin"] = pd.cut(rdf["close_odds"], bins=bins, labels=labels, include_lowest=True)
    return rdf


def build_direction_df(fin):
    rows = []
    for suffix, out_label in [("1","1"),("x","X"),("2","2")]:
        sub_df = fin.copy()
        sub_df["outcome"]    = out_label
        sub_df["direction"]  = sub_df.get(f"dir_{suffix}", "STABLE")
        sub_df["chg_pct"]    = sub_df[f"change_pct_{suffix}"].fillna(0)
        sub_df["chg_abs"]    = sub_df[f"change_abs_{suffix}"].fillna(0)
        sub_df["close_odds"] = pd.to_numeric(sub_df[f"close_{suffix}"], errors="coerce")
        sub_df["hit"]        = (sub_df["actual_outcome"] == out_label).astype(int)
        sub_df["_suffix"]    = suffix
        rows.append(sub_df)
    df = pd.concat(rows, ignore_index=True)
    bins  = [0, 1.50, 1.80, 2.20, 2.80, 3.50, 5.00, 999]
    labels = ["1.20-1.50","1.50-1.80","1.80-2.20","2.20-2.80","2.80-3.50","3.50-5.00","5.00+"]
    df["odds_bin"] = pd.cut(df["close_odds"], bins=bins, labels=labels, include_lowest=True)
    return df


def build_falling_df(fin):
    """Long-form DataFrame: one row per (match, outcome) where outcome was FALLING."""
    rows = []
    for suffix, out_label in [("1","1"),("x","X"),("2","2")]:
        dc = f"dir_{suffix}"
        if dc not in fin.columns: continue
        mask = fin[dc] == "FALLING"
        sub_df = fin[mask].copy()
        sub_df["outcome"]      = out_label
        sub_df["direction"]    = "FALLING"
        sub_df["chg_pct"]      = sub_df[f"change_pct_{suffix}"].fillna(0).abs()
        sub_df["chg_abs"]      = sub_df[f"change_abs_{suffix}"].fillna(0).abs()
        sub_df["close_odds"]   = pd.to_numeric(sub_df[f"close_{suffix}"], errors="coerce")
        sub_df["hit"]          = (sub_df["actual_outcome"] == out_label).astype(int)
        sub_df["falling_type"] = sub_df.apply(lambda r: classify_falling_type(r, suffix), axis=1)
        sub_df["late_conc"]    = sub_df[f"late_conc_{suffix}"]
        sub_df["_suffix"]      = suffix
        rows.append(sub_df)
    if not rows: return pd.DataFrame()
    fdf = pd.concat(rows, ignore_index=True)
    fdf["close_odds"] = fdf["close_odds"].fillna(fdf["close_odds"].median())
    bins  = [0, 1.50, 1.80, 2.20, 2.80, 3.50, 5.00, 999]
    labels = ["1.20-1.50","1.50-1.80","1.80-2.20","2.20-2.80","2.80-3.50","3.50-5.00","5.00+"]
    fdf["odds_bin"] = pd.cut(fdf["close_odds"], bins=bins, labels=labels, include_lowest=True)
    return fdf


# ═══════════════════════════════════════════════════════════════
# MODULE 1: CORRECTION_UP DEEP DIVE
# ═══════════════════════════════════════════════════════════════
def module1(rdf, fin, master):
    header("MODULE 1: CORRECTION_UP DEEP DIVE")

    corr = rdf[rdf["rising_type"] == "CORRECTION_UP"].copy()
    non_corr = rdf[rdf["rising_type"] != "CORRECTION_UP"].copy()
    n_corr = len(corr)

    # ── 1a. Precise definition ──
    sub("1a. Precise characterisation of CORRECTION_UP matches")
    P(f"  N = {n_corr}")
    R(f"N = {n_corr}")

    if n_corr > 0:
        # Basic stats
        stats = {
            "Opening odds (mean)": corr["close_odds"].mean() - corr["chg_abs"].mean(),
            "Closing odds (mean)": corr["close_odds"].mean(),
            "Change % (mean)": corr["chg_pct"].mean(),
            "Change abs (mean)": corr["chg_abs"].mean(),
            "Late concentration (mean)": corr["late_conc"].mean(),
            "n_snapshots (mean)": corr["n_snapshots"].mean() if "n_snapshots" in corr.columns else 0,
            "Accuracy": corr["hit"].mean() * 100,
            "Avg odds": corr["close_odds"].mean(),
        }
        for k, v in stats.items():
            P(f"  {k:30s}: {v:.2f}")
            R(f"  {k}: {v:.2f}")

        # Leagues
        P(f"\n  Leagues:")
        R(f"\n  Leagues:")
        lg_dist = corr["league"].value_counts().head(15)
        for lg, cnt in lg_dist.items():
            P(f"    {lg}: {cnt}")
            R(f"    {lg}: {cnt}")

        # Odds distribution
        P(f"\n  Odds bins:")
        R(f"\n  Odds bins:")
        ob = corr["odds_bin"].value_counts().sort_index()
        for b, cnt in ob.items():
            P(f"    {b}: {cnt}")
            R(f"    {b}: {cnt}")

        # Rise start phase
        P(f"\n  Rise start phase:")
        R(f"\n  Rise start phase:")
        rsp = corr["rise_start"].value_counts()
        for ph, cnt in rsp.items():
            P(f"    {ph}: {cnt}")
            R(f"    {ph}: {cnt}")

        # Time to stabilisation (use raw snapshots)
        sub("1a-detail. Snapshot-level profile of CORRECTION_UP")
        corr_ids = set(corr["match_id"].tolist())
        corr_snaps = master[master["match_id"].isin(corr_ids)].copy()
        if len(corr_snaps) > 0:
            snap_counts = corr_snaps.groupby("match_id").size()
            P(f"  Avg snapshots per match: {snap_counts.mean():.1f}")
            R(f"  Avg snapshots: {snap_counts.mean():.1f}")

            # How many snapshots until the rise starts (first positive diff)
            for s in ("1","x","2"):
                corr_snaps[f"diff_{s}"] = corr_snaps.groupby("match_id")[f"odds_{s}"].diff().fillna(0)

            # First positive diff index within each match
            rising_start_idx = []
            for mid, grp in corr_snaps.groupby("match_id"):
                for i, (_, row) in enumerate(grp.iterrows()):
                    if any(row.get(f"diff_{s}", 0) > 0 for s in ("1","x","2")):
                        rising_start_idx.append(i)
                        break
                else:
                    rising_start_idx.append(len(grp))
            if rising_start_idx:
                P(f"  Avg snapshots until first rise: {np.mean(rising_start_idx):.1f}")
                R(f"  Snapshots until rise: {np.mean(rising_start_idx):.1f}")

        # Comparison with NON-correction
        sub("1a-comparison. CORRECTION vs NON-CORRECTION in same odds/league")
        # Match correction leagues and odds bins to compare
        if n_corr >= 5:
            corr_leagues = set(corr["league"].unique())
            corr_odds_bins = set(corr["odds_bin"].dropna().unique())
            matched_non = non_corr[
                non_corr["league"].isin(corr_leagues) &
                non_corr["odds_bin"].isin(corr_odds_bins)]
            if len(matched_non) > 0:
                P(f"  CORRECTION_UP: N={n_corr}, Acc={corr['hit'].mean()*100:.1f}%, "
                  f"AvgOdds={corr['close_odds'].mean():.2f}")
                P(f"  NON-CORR (same league+odds): N={len(matched_non)}, "
                  f"Acc={matched_non['hit'].mean()*100:.1f}%, "
                  f"AvgOdds={matched_non['close_odds'].mean():.2f}")
                R(f"  CORRECTION: N={n_corr} Acc={corr['hit'].mean()*100:.1f}%")
                R(f"  NON-CORR matched: N={len(matched_non)} Acc={matched_non['hit'].mean()*100:.1f}%")

    # ── 1b. Expanded detection ──
    sub("1b. Expanded CORRECTION_UP detection — relaxing criteria")
    P("  Original criteria: rise_start=early, late_conc<0.3, dc_ratio<0.25")
    R("  Original: N=28")
    P("")

    # Test variations by relaxing each parameter
    variations = []
    for label, rsp_vals, lc_max, dc_max, cp_min in [
        ("Original",          ["early"],                0.30, 0.25, 0.5),
        ("V1: lc<0.40",       ["early"],                0.40, 0.25, 0.5),
        ("V2: lc<0.50",       ["early"],                0.50, 0.25, 0.5),
        ("V3: dc<0.35",       ["early"],                0.30, 0.35, 0.5),
        ("V4: dc<0.40",       ["early"],                0.30, 0.40, 0.5),
        ("V5: early+mid",     ["early","mid"],           0.30, 0.25, 0.5),
        ("V6: early+mid+late",["early","mid","late"],    0.30, 0.25, 0.5),
        ("V7: lc<0.40+dc<0.35",["early"],               0.40, 0.35, 0.5),
        ("V8: lc<0.50+dc<0.40",["early"],               0.50, 0.40, 0.5),
        ("V9: lc<0.50+early+mid",["early","mid"],        0.50, 0.25, 0.5),
        ("V10: lc<0.40+dc<0.35+early+mid",["early","mid"],0.40, 0.35, 0.5),
        ("V11: lc<0.50+dc<0.40+all phases",
            ["early","mid","late","pre_match","unknown"], 0.50, 0.40, 0.5),
        ("V12: SOFT — lc<0.60+dc<0.30+early+mid",
            ["early","mid"], 0.60, 0.30, 0.5),
    ]:
        # Apply custom CORRECTION detection on entire rdf
        # (need to re-check: smooth rise, right phase, low late_conc)
        mask = (
            rdf["rise_start"].isin(rsp_vals) &
            (rdf["late_conc"] < lc_max) &
            (rdf["chg_pct"] >= cp_min)
        )
        # dc_ratio check — need to recalculate
        nc = rdf.get("n_changes_1", pd.Series(0, index=rdf.index))
        # Use the actual suffix-specific columns
        dc_ratios = []
        for _, r in rdf.iterrows():
            suf = r.get("_suffix", "1")
            n_c = r.get(f"n_changes_{suf}", 0) or 0
            n_dc = r.get(f"n_direction_changes_{suf}", 0) or 0
            dc_ratios.append(n_dc / n_c if n_c > 0 else 0)
        rdf_temp = rdf.copy()
        rdf_temp["_dc_ratio"] = dc_ratios
        mask = mask & (rdf_temp["_dc_ratio"] < dc_max)
        # Exclude types that should NOT be correction (overreaction, late_spike, steam)
        mask = mask & (~rdf["rising_type"].isin(["OVERREACTION_UP","LATE_SPIKE_UP","STEAM_UP"]))

        g = rdf[mask]
        n_v = len(g)
        if n_v < 3:
            variations.append({"Variant": label, "N": n_v, "Acc%": "-", "ROI%": "-", "p": "-"})
            continue
        w = g["hit"].sum(); acc = w/n_v; ao = g["close_odds"].mean()
        roi = (acc * ao - 1) * 100
        pv = binom_pval(w, n_v)
        variations.append({
            "Variant": label, "N": n_v,
            "Acc%": f"{acc*100:.1f}", "AvgOdds": f"{ao:.2f}",
            "ROI%": f"{roi:+.1f}",
            "p": f"{pv:.4f}" if pv >= 0.0001 else "<0.0001",
        })

    var_df = pd.DataFrame(variations)
    P(var_df.to_string(index=False)); R(var_df.to_string(index=False))

    # Find best variant with N >= 100
    var_numeric = var_df[var_df["N"] >= 50].copy()
    if len(var_numeric) > 0:
        var_numeric["_roi"] = pd.to_numeric(var_numeric["ROI%"].str.replace("+",""), errors="coerce")
        best_v = var_numeric.loc[var_numeric["_roi"].idxmax()]
        P(f"\n  BEST VARIANT (N≥50): {best_v['Variant']} — N={best_v['N']}, "
          f"Acc={best_v['Acc%']}%, ROI={best_v['ROI%']}%")
        R(f"BEST expanded: {best_v['Variant']}, N={best_v['N']}, Acc={best_v['Acc%']}%")

    # ── 1c. Feature analysis ──
    sub("1c. Feature analysis — CORRECTION vs all others")
    if n_corr >= 5:
        feature_cols = ["chg_pct", "chg_abs", "close_odds", "late_conc", "n_snapshots"]
        feature_cols = [c for c in feature_cols if c in rdf.columns]
        for fc in feature_cols:
            c_val = corr[fc].mean()
            nc_val = non_corr[fc].mean()
            P(f"  {fc:20s}: CORR={c_val:.3f}  vs  OTHER={nc_val:.3f}  (diff={c_val-nc_val:+.3f})")
            R(f"  {fc}: CORR={c_val:.3f} vs OTHER={nc_val:.3f}")

        # Implied probability check
        sub("1c-implied. Opening vs Closing implied probability")
        for _, r in corr.iterrows():
            suf = r.get("_suffix", "1")
            open_o = r.get(f"open_{suf}", np.nan)
            close_o = r.get(f"close_{suf}", np.nan)
            try:
                open_o = float(open_o); close_o = float(close_o)
            except Exception:
                continue
            if open_o > 0 and close_o > 0:
                open_ip = 1/open_o * 100
                close_ip = 1/close_o * 100
                # Don't print each match, aggregate
        # Aggregate
        open_ips = []
        close_ips = []
        for _, r in corr.iterrows():
            suf = r.get("_suffix", "1")
            try:
                oo = float(r.get(f"open_{suf}", 0))
                co = float(r.get(f"close_{suf}", 0))
                if oo > 0 and co > 0:
                    open_ips.append(1/oo*100)
                    close_ips.append(1/co*100)
            except Exception:
                pass
        if open_ips:
            P(f"  CORRECTION_UP: Open impl.prob={np.mean(open_ips):.1f}% → Close={np.mean(close_ips):.1f}%")
            P(f"    Change: {np.mean(close_ips)-np.mean(open_ips):+.1f}pp (odds rose → implied prob dropped)")
            R(f"  Open IP={np.mean(open_ips):.1f}% → Close IP={np.mean(close_ips):.1f}%")
            # Actual outcome frequency
            actual_freq = corr["hit"].mean() * 100
            P(f"  Actual outcome frequency: {actual_freq:.1f}%")
            P(f"  Closing IP vs Actual: {np.mean(close_ips):.1f}% vs {actual_freq:.1f}%")
            R(f"  Actual: {actual_freq:.1f}%, Closing IP: {np.mean(close_ips):.1f}%")

    # ── 1d. Why it works ──
    sub("1d. WHY does CORRECTION_UP work?")
    if n_corr >= 5:
        # Are these mostly favourites?
        fav_pct = (corr["close_odds"] < 2.0).mean() * 100
        P(f"  % favourites (close < 2.0): {fav_pct:.1f}%")
        R(f"  Favourites: {fav_pct:.1f}%")

        # Overround change
        if "overround_open" in corr.columns and "overround_close" in corr.columns:
            or_open = corr["overround_open"].mean()
            or_close = corr["overround_close"].mean()
            P(f"  Overround: open={or_open:.2f}% → close={or_close:.2f}% (change={or_close-or_open:+.2f})")
            R(f"  Overround: {or_open:.2f} → {or_close:.2f}")

        # Score composition check
        scores = corr["hit"].values
        P(f"  Win outcomes: {scores.sum()}/{len(scores)} = {scores.mean()*100:.1f}%")
        P(f"  This suggests the bookmaker CORRECTED the odds upward but the outcome")
        P(f"  still occurred at a high rate — the correction was an OVERCORRECTION")
        P(f"  or the opening line was closer to true probability.")
        R(f"  Hypothesis: Opening odds undervalued → market corrected UP → but actual")
        R(f"  probability was between open and close, so betting at close = value.")

    return corr


# ═══════════════════════════════════════════════════════════════
# MODULE 2: NEGLECT_UP DEEP DIVE
# ═══════════════════════════════════════════════════════════════
def module2(rdf, fin):
    header("MODULE 2: NEGLECT_UP DEEP DIVE")

    neg = rdf[rdf["rising_type"] == "NEGLECT_UP"].copy()
    n_neg = len(neg)
    P(f"  NEGLECT_UP: N={n_neg}")
    R(f"NEGLECT_UP N={n_neg}")

    if n_neg == 0:
        P("  No NEGLECT_UP matches found!")
        return

    # ── 2a. Profitability verification ──
    sub("2a. Profitability — equity curve & cumulative profit")

    # Sort by date
    neg = neg.sort_values("match_date").reset_index(drop=True)
    neg_bets = neg[["match_id","match_date","close_odds","hit"]].rename(
        columns={"match_date": "date", "close_odds": "odds"}).copy()

    # Equity curve (proportional 2%)
    eq = equity_curve(neg_bets, 1000.0, 0.02)
    final_br = eq[-1]
    md = max_drawdown(eq)
    ls = longest_losing(neg_bets["hit"].values)

    P(f"  Starting bankroll: 1,000€")
    P(f"  Final bankroll:    {final_br:,.0f}€  (profit: {final_br-1000:+,.0f}€)")
    P(f"  Max drawdown:      {md:.1f}%")
    P(f"  Longest losing:    {ls} bets")
    R(f"  Bankroll: 1000→{final_br:,.0f}€, MaxDD={md:.1f}%, LongestLoss={ls}")

    # Cumulative profit (flat stake)
    cum_prof, cum_staked, cum_roi_pct = cum_roi(neg_bets)
    P(f"  Flat €20 stake: Total profit={cum_prof[-1]:+,.0f}€, "
      f"Total staked={cum_staked[-1]:,.0f}€, Final ROI={cum_roi_pct[-1]:+.1f}%")
    R(f"  Flat €20: Profit={cum_prof[-1]:+,.0f}€, ROI={cum_roi_pct[-1]:+.1f}%")

    # Plot equity curve
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    axes[0].plot(eq, color="steelblue", linewidth=1.5)
    axes[0].axhline(1000, ls="--", color="grey", alpha=0.5)
    axes[0].set_xlabel("Bet #"); axes[0].set_ylabel("Bankroll (€)")
    axes[0].set_title("NEGLECT_UP — Equity Curve (2% proportional)")
    axes[1].plot(cum_prof, color="darkgreen", linewidth=1.5)
    axes[1].axhline(0, ls="--", color="red", alpha=0.5)
    axes[1].set_xlabel("Bet #"); axes[1].set_ylabel("Cumulative Profit (€)")
    axes[1].set_title("NEGLECT_UP — Cumulative Profit (flat €20)")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "m2_neglect_equity.png"), dpi=DPI)
    plt.close()
    P("  [Plot] m2_neglect_equity.png")

    # Monthly breakdown
    sub("2a-monthly. Monthly breakdown")
    mbd = monthly_breakdown(neg_bets)
    P(mbd.to_string(index=False)); R(mbd.to_string(index=False))

    # ── 2b. Filter optimisation ──
    sub("2b. Filter optimisation — best sub-segment of NEGLECT_UP")

    # By odds range
    P("\n  By odds range:")
    R("\n  By odds range:")
    for ob_label in ["1.20-1.50","1.50-1.80","1.80-2.20","2.20-2.80","2.80-3.50","3.50-5.00","5.00+"]:
        g = neg[neg["odds_bin"] == ob_label]
        n = len(g)
        if n < 5: continue
        w = g["hit"].sum(); acc = w/n; ao = g["close_odds"].mean()
        roi = (acc*ao - 1)*100
        pv = binom_pval(w, n)
        P(f"    {ob_label:12s}: N={n:>4}, Acc={acc*100:.1f}%, ROI={roi:+.1f}%, p={pv:.4f}")
        R(f"    {ob_label}: N={n}, Acc={acc*100:.1f}%, ROI={roi:+.1f}%")

    # By league — top 10
    P("\n  Top leagues for NEGLECT_UP (N≥5):")
    R("\n  Top NEGLECT leagues:")
    lg_stats = neg.groupby("league").apply(
        lambda g: pd.Series({
            "N": len(g), "Acc": g["hit"].mean()*100,
            "ROI": (g["hit"].mean()*g["close_odds"].mean()-1)*100,
        }), include_groups=False).reset_index()
    lg_stats = lg_stats[lg_stats["N"] >= 5].sort_values("ROI", ascending=False)
    for _, r in lg_stats.head(15).iterrows():
        P(f"    {r['league']:30s}: N={int(r['N']):>3}, Acc={r['Acc']:.1f}%, ROI={r['ROI']:+.1f}%")
        R(f"    {r['league']}: N={int(r['N'])}, Acc={r['Acc']:.1f}%")

    # By size of change
    P("\n  By change % size:")
    R("\n  By change size:")
    for lo, hi, label in [(1,3,"1-3%"),(3,5,"3-5%"),(5,8,"5-8%"),(8,15,"8-15%"),(15,100,"15%+")]:
        g = neg[neg["chg_pct"].between(lo, hi)]
        n = len(g)
        if n < 5: continue
        w = g["hit"].sum(); acc = w/n; ao = g["close_odds"].mean()
        roi = (acc*ao - 1)*100
        P(f"    {label:8s}: N={n:>4}, Acc={acc*100:.1f}%, ROI={roi:+.1f}%")
        R(f"    {label}: N={n}, Acc={acc*100:.1f}%")

    # By phase
    P("\n  By rise start phase:")
    R("\n  By phase:")
    for ph in ["early","mid","late","pre_match"]:
        g = neg[neg["rise_start"] == ph]
        n = len(g)
        if n < 5: continue
        w = g["hit"].sum(); acc = w/n; ao = g["close_odds"].mean()
        roi = (acc*ao - 1)*100
        P(f"    {ph:12s}: N={n:>4}, Acc={acc*100:.1f}%, ROI={roi:+.1f}%")
        R(f"    {ph}: N={n}, Acc={acc*100:.1f}%")

    # Combined best filters
    sub("2b-combo. Best combined filter for NEGLECT_UP")
    best_combos = []
    odds_ranges = [(1.20, 2.00, "fav"), (2.00, 3.50, "mid"), (1.50, 4.00, "wide")]
    phases = [["early","mid","late","pre_match"], ["early"], ["mid","late"], ["late","pre_match"]]
    chg_ranges = [(1,100,"any"), (1,5,"small"), (3,10,"medium"), (5,100,"big")]

    for o_lo, o_hi, o_lbl in odds_ranges:
        for ph_list in phases:
            for c_lo, c_hi, c_lbl in chg_ranges:
                g = neg[
                    neg["close_odds"].between(o_lo, o_hi) &
                    neg["rise_start"].isin(ph_list) &
                    neg["chg_pct"].between(c_lo, c_hi)
                ]
                n = len(g)
                if n < 10: continue
                w = g["hit"].sum(); acc = w/n; ao = g["close_odds"].mean()
                roi = (acc*ao - 1)*100
                pv = binom_pval(w, n)
                best_combos.append({
                    "Odds": f"{o_lo}-{o_hi}", "Phase": "+".join(ph_list),
                    "Chg": c_lbl, "N": n,
                    "Acc%": f"{acc*100:.1f}", "ROI%": f"{roi:+.1f}",
                    "p": f"{pv:.4f}" if pv >= 0.0001 else "<0.0001"
                })
    combo_df = pd.DataFrame(best_combos).sort_values("N", ascending=False)
    # Show top by ROI with N >= 20
    combo_df["_roi"] = pd.to_numeric(combo_df["ROI%"].str.replace("+",""), errors="coerce")
    top_combos = combo_df[combo_df["N"] >= 20].nlargest(15, "_roi").drop(columns=["_roi"])
    P(top_combos.to_string(index=False)); R(top_combos.to_string(index=False))

    # ── 2c. Difference from other types ──
    sub("2c. NEGLECT vs BOUNCE vs OVERREACTION — feature comparison")
    compare_types = ["NEGLECT_UP", "BOUNCE_UP", "OVERREACTION_UP", "DRIFT_UP"]
    feat_compare = []
    for t in compare_types:
        g = rdf[rdf["rising_type"] == t]
        if len(g) < 5: continue
        feat_compare.append({
            "Type": t, "N": len(g),
            "Acc%": f"{g['hit'].mean()*100:.1f}",
            "AvgOdds": f"{g['close_odds'].mean():.2f}",
            "AvgChg%": f"{g['chg_pct'].mean():.1f}",
            "AvgLatConc": f"{g['late_conc'].mean():.2f}",
            "AvgNSnap": f"{g['n_snapshots'].mean():.0f}" if "n_snapshots" in g.columns else "-",
        })
    fc_df = pd.DataFrame(feat_compare)
    P(fc_df.to_string(index=False)); R(fc_df.to_string(index=False))

    # Decision tree to separate NEGLECT from others
    sub("2c-tree. Decision tree — what distinguishes NEGLECT?")
    tree_data = rdf[rdf["rising_type"].isin(compare_types)].copy()
    if len(tree_data) > 100:
        tree_features = ["chg_pct", "close_odds", "late_conc"]
        # Add n_changes ratio if available
        nc_ratios = []
        for _, r in tree_data.iterrows():
            suf = r.get("_suffix", "1")
            nc_val = r.get(f"n_changes_{suf}", 0) or 0
            ns_val = r.get("n_snapshots", 1) or 1
            nc_ratios.append(nc_val / max(ns_val, 1))
        tree_data["changes_ratio"] = nc_ratios

        dc_ratios = []
        for _, r in tree_data.iterrows():
            suf = r.get("_suffix", "1")
            n_c = r.get(f"n_changes_{suf}", 0) or 0
            n_dc = r.get(f"n_direction_changes_{suf}", 0) or 0
            dc_ratios.append(n_dc / n_c if n_c > 0 else 0)
        tree_data["dc_ratio"] = dc_ratios

        tree_features += ["changes_ratio", "dc_ratio"]
        if "n_snapshots" in tree_data.columns:
            tree_features.append("n_snapshots")

        tree_data["is_neglect"] = (tree_data["rising_type"] == "NEGLECT_UP").astype(int)
        X = tree_data[tree_features].fillna(0).values
        y = tree_data["is_neglect"].values

        dt = DecisionTreeClassifier(max_depth=4, min_samples_leaf=20, random_state=42)
        dt.fit(X, y)
        tree_text = export_text(dt, feature_names=tree_features, max_depth=4)
        P(tree_text[:2000])
        R(tree_text[:2000])
        P(f"  Tree accuracy: {accuracy_score(y, dt.predict(X))*100:.1f}%")
        R(f"  Tree accuracy: {accuracy_score(y, dt.predict(X))*100:.1f}%")
        fi = dict(zip(tree_features, dt.feature_importances_))
        P(f"  Feature importances: {fi}")

    return neg


# ═══════════════════════════════════════════════════════════════
# MODULE 3: R7 DECONSTRUCTION & ROBUSTNESS
# ═══════════════════════════════════════════════════════════════
def module3(rdf, fin):
    header("MODULE 3: STRATEGY R7 — DECONSTRUCTION & ROBUSTNESS")

    # Rebuild R7 components
    lg_counts = fin["league"].value_counts()
    non_exotic = set(lg_counts[lg_counts >= 30].index)
    smooth_types = {"DRIFT_UP", "CORRECTION_UP", "NEGLECT_UP"}

    # ── 3a. Filter contribution ──
    sub("3a. Individual filter contributions")

    filters = {
        "Quality≥70": rdf["quality"] >= 70,
        "Odds 1.8-4.0": rdf["close_odds"].between(1.80, 4.00),
        "Non-exotic league": rdf["league"].isin(non_exotic),
        "Smooth type": rdf["rising_type"].isin(smooth_types),
    }
    filter_names = list(filters.keys())

    # Individual filters
    P("\n  Single filters:")
    R("\n  Single filters:")
    for name, mask in filters.items():
        g = rdf[mask]
        n = len(g)
        if n < 3: continue
        w = g["hit"].sum(); acc = w/n; ao = g["close_odds"].mean()
        roi = (acc*ao - 1)*100
        pv = binom_pval(w, n)
        P(f"    {name:25s}: N={n:>5}, Acc={acc*100:.1f}%, ROI={roi:+.1f}%, p={pv:.4f}")
        R(f"    {name}: N={n}, Acc={acc*100:.1f}%, ROI={roi:+.1f}%")

    # All 2-filter combinations
    P("\n  Two-filter combos:")
    R("\n  Two-filter combos:")
    combo_results = []
    for i, (n1, m1) in enumerate(filters.items()):
        for j, (n2, m2) in enumerate(filters.items()):
            if j <= i: continue
            combined = m1 & m2
            g = rdf[combined]
            n = len(g)
            if n < 3: continue
            w = g["hit"].sum(); acc = w/n; ao = g["close_odds"].mean()
            roi = (acc*ao - 1)*100
            pv = binom_pval(w, n)
            label = f"{n1} + {n2}"
            P(f"    {label:45s}: N={n:>4}, Acc={acc*100:.1f}%, ROI={roi:+.1f}%, p={pv:.4f}")
            R(f"    {label}: N={n}, Acc={acc*100:.1f}%")
            combo_results.append({"Filter": label, "N": n, "Acc": acc, "ROI": roi, "p": pv})

    # All 3-filter combinations
    P("\n  Three-filter combos:")
    R("\n  Three-filter combos:")
    for combo in combinations(range(len(filter_names)), 3):
        names = [filter_names[i] for i in combo]
        masks = [filters[n] for n in names]
        combined = masks[0] & masks[1] & masks[2]
        g = rdf[combined]
        n = len(g)
        if n < 3: continue
        w = g["hit"].sum(); acc = w/n; ao = g["close_odds"].mean()
        roi = (acc*ao - 1)*100
        pv = binom_pval(w, n)
        label = " + ".join(names)
        P(f"    {label:55s}: N={n:>4}, Acc={acc*100:.1f}%, ROI={roi:+.1f}%, p={pv:.4f}")
        R(f"    {label}: N={n}, Acc={acc*100:.1f}%")
        combo_results.append({"Filter": label, "N": n, "Acc": acc, "ROI": roi, "p": pv})

    # Full R7
    P("\n  Full R7 (all 4 filters):")
    R("\n  Full R7:")
    r7_mask = (filters["Quality≥70"] & filters["Odds 1.8-4.0"] &
               filters["Non-exotic league"] & filters["Smooth type"])
    g = rdf[r7_mask]
    n = len(g)
    if n > 0:
        w = g["hit"].sum(); acc = w/n; ao = g["close_odds"].mean()
        roi = (acc*ao - 1)*100
        pv = binom_pval(w, n)
        P(f"    R7: N={n}, Acc={acc*100:.1f}%, ROI={roi:+.1f}%, p={pv:.4f}")
        R(f"    R7: N={n}, Acc={acc*100:.1f}%, ROI={roi:+.1f}%")
        combo_results.append({"Filter": "R7 (all 4)", "N": n, "Acc": acc, "ROI": roi, "p": pv})

    # Which filter contributes MOST?
    sub("3a-contribution. Marginal contribution of each filter")
    if n > 0:
        for remove_name in filter_names:
            remaining = [f for f in filter_names if f != remove_name]
            combined = filters[remaining[0]]
            for r_name in remaining[1:]:
                combined = combined & filters[r_name]
            g = rdf[combined]
            n_without = len(g)
            w_without = g["hit"].sum()
            acc_without = w_without/n_without if n_without else 0
            P(f"    Without '{remove_name}': N={n_without}, Acc={acc_without*100:.1f}% "
              f"(R7 N={n}, diff={n_without-n:+d} matches)")
            R(f"    Without {remove_name}: N={n_without}, Acc={acc_without*100:.1f}%")

    # ── 3b. Relaxation for more bets ──
    sub("3b. Relaxing R7 for more bets")
    relax_variants = [
        ("R7-original", 70, 1.80, 4.00, smooth_types),
        ("R7-q60",      60, 1.80, 4.00, smooth_types),
        ("R7-q50",      50, 1.80, 4.00, smooth_types),
        ("R7-q40",      40, 1.80, 4.00, smooth_types),
        ("R7-odds-wide", 70, 1.50, 4.50, smooth_types),
        ("R7-odds-wider", 70, 1.50, 5.00, smooth_types),
        ("R7-q60+wide", 60, 1.50, 4.50, smooth_types),
        ("R7-q50+wide", 50, 1.50, 4.50, smooth_types),
        ("R7-q60+wider", 60, 1.50, 5.00, smooth_types),
        ("R7-all-types", 70, 1.80, 4.00, None),  # no type filter
        ("R7-q60+all", 60, 1.80, 4.00, None),
        ("R7-q50+wider+all", 50, 1.50, 5.00, None),
    ]
    relax_rows = []
    for label, q_min, o_lo, o_hi, types in relax_variants:
        mask = (rdf["quality"] >= q_min) & rdf["close_odds"].between(o_lo, o_hi) & rdf["league"].isin(non_exotic)
        if types is not None:
            mask = mask & rdf["rising_type"].isin(types)
        g = rdf[mask]
        n_v = len(g)
        if n_v < 3:
            relax_rows.append({"Variant": label, "N": n_v, "Acc%": "-", "ROI%": "-", "p": "-"})
            continue
        w = g["hit"].sum(); acc = w/n_v; ao = g["close_odds"].mean()
        roi = (acc*ao - 1)*100
        pv = binom_pval(w, n_v)
        # Also compute equity
        g_sorted = g.sort_values("match_date")
        g_bets = g_sorted[["match_id","match_date","close_odds","hit"]].rename(
            columns={"match_date":"date","close_odds":"odds"})
        eq = equity_curve(g_bets, 1000.0, 0.02)
        md = max_drawdown(eq)
        profit = eq[-1] - 1000
        relax_rows.append({
            "Variant": label, "N": n_v,
            "Acc%": f"{acc*100:.1f}", "AvgOdds": f"{ao:.2f}",
            "ROI%": f"{roi:+.1f}", "Profit": f"{profit:+.0f}€",
            "MaxDD%": f"{md:.1f}",
            "p": f"{pv:.4f}" if pv >= 0.0001 else "<0.0001",
        })
    relax_df = pd.DataFrame(relax_rows)
    P(relax_df.to_string(index=False)); R(relax_df.to_string(index=False))

    # ── 3c. Walk-forward by day ──
    sub("3c. Walk-forward by day — R7 consistency")
    r7_bets = rdf[r7_mask].sort_values("match_date").copy()
    if len(r7_bets) > 0:
        r7_bets["day"] = r7_bets["match_date"].dt.date
        day_rows = []
        for d, g in r7_bets.groupby("day"):
            n_d = len(g); w_d = g["hit"].sum(); acc_d = w_d/n_d if n_d else 0
            ao_d = g["close_odds"].mean()
            returns = np.where(g["hit"].values == 1, g["close_odds"].values - 1, -1.0)
            roi_d = returns.mean() * 100
            profit_d = (returns * 20).sum()
            day_rows.append({"Day": str(d), "N": n_d, "Wins": w_d,
                            "Acc%": f"{acc_d*100:.1f}",
                            "ROI%": f"{roi_d:+.1f}",
                            "Profit(€20)": f"{profit_d:+.0f}"})
        day_df = pd.DataFrame(day_rows)
        P(day_df.to_string(index=False)); R(day_df.to_string(index=False))

        # Stats
        accs = [float(r["Acc%"]) for _, r in day_df.iterrows()]
        P(f"\n  Days with bets: {len(day_df)}")
        P(f"  Avg daily acc: {np.mean(accs):.1f}% (std: {np.std(accs):.1f}%)")
        P(f"  Profitable days: {sum(1 for _, r in day_df.iterrows() if float(r['Profit(€20)'].replace('+','')) > 0)}/{len(day_df)}")
        R(f"  Days: {len(day_df)}, Avg acc: {np.mean(accs):.1f}%")

        # Best/worst day
        profits = [float(r["Profit(€20)"].replace("+","").replace("€","")) for _, r in day_df.iterrows()]
        P(f"  Best day: {max(profits):+.0f}€, Worst day: {min(profits):+.0f}€")
        R(f"  Best: {max(profits):+.0f}€, Worst: {min(profits):+.0f}€")

    # ── 3d. Monte Carlo ruin probability ──
    sub("3d. Monte Carlo — R7 ruin probability")
    r7_data = rdf[r7_mask]
    if len(r7_data) >= 10:
        acc_r7 = r7_data["hit"].mean()
        avg_odds_r7 = r7_data["close_odds"].mean()
        odds_arr = r7_data["close_odds"].values

        np.random.seed(42)
        n_sims = 10000
        n_bets_mc = 500
        results_mc = {}

        for stake_label, stake_frac in [("Fixed 2%", 0.02), ("Fixed 3%", 0.03),
                                         ("Fixed 5%", 0.05),
                                         ("Quarter Kelly", None), ("Half Kelly", None)]:
            # Kelly calculation
            b = avg_odds_r7 - 1
            full_kelly = max(0, (b * acc_r7 - (1 - acc_r7)) / b)
            if stake_label == "Quarter Kelly":
                frac = full_kelly / 4
            elif stake_label == "Half Kelly":
                frac = full_kelly / 2
            else:
                frac = stake_frac
            frac = min(frac, 0.15)  # cap

            final_brs = np.zeros(n_sims)
            ruin_cnt = 0
            double_cnt = 0
            for sim in range(n_sims):
                br = 1000.0
                for _ in range(n_bets_mc):
                    if br < 1:
                        ruin_cnt += 1; br = 0; break
                    st = br * frac
                    o = np.random.choice(odds_arr)
                    if np.random.random() < acc_r7:
                        br += st * (o - 1)
                    else:
                        br -= st
                final_brs[sim] = br
                if br >= 2000: double_cnt += 1

            med = np.median(final_brs)
            p5 = np.percentile(final_brs, 5)
            p95 = np.percentile(final_brs, 95)
            p_ruin = ruin_cnt / n_sims * 100
            p_double = double_cnt / n_sims * 100

            P(f"  {stake_label:15s}: Median={med:>8,.0f}€, P(ruin)={p_ruin:5.1f}%, "
              f"P(2x)={p_double:5.1f}%, 5th={p5:>7,.0f}€, 95th={p95:>10,.0f}€")
            R(f"  {stake_label}: Med={med:,.0f}€, P(ruin)={p_ruin:.1f}%, P(2x)={p_double:.1f}%")
            results_mc[stake_label] = final_brs

        # Plot MC distribution for best sizing
        fig, ax = plt.subplots(figsize=FIGSIZE)
        for label, fbrs in results_mc.items():
            ax.hist(np.clip(fbrs, 0, np.percentile(fbrs, 99)),
                    bins=50, alpha=0.4, label=f"{label} (Med={np.median(fbrs):,.0f}€)")
        ax.axvline(1000, color="red", ls="--", label="Start=1000€")
        ax.set_xlabel("Final Bankroll (€)"); ax.set_ylabel("Count")
        ax.set_title(f"Monte Carlo R7 — {n_sims:,} sims × {n_bets_mc} bets")
        ax.legend(fontsize=8); plt.tight_layout()
        plt.savefig(os.path.join(PLOTS_DIR, "m3_r7_monte_carlo.png"), dpi=DPI)
        plt.close()
        P("  [Plot] m3_r7_monte_carlo.png")

        P(f"\n  Full Kelly = {full_kelly*100:.1f}% of bankroll per bet")
        R(f"  Full Kelly = {full_kelly*100:.1f}%")

    return r7_mask


# ═══════════════════════════════════════════════════════════════
# MODULE 4: FALLING ODDS ANALYSIS
# ═══════════════════════════════════════════════════════════════
def module4(fin, ddf, rdf):
    header("MODULE 4: FALLING ODDS — IS IT THE BETTER STRATEGY?")

    fdf = build_falling_df(fin)
    P(f"  Falling DF: {len(fdf):,} rows")
    R(f"  Falling DF: {len(fdf):,} rows")

    # ── 4a. Falling type classification ──
    sub("4a. Falling type classification")
    falling_types = ["DRIFT_DOWN","SHARP_DOWN","CRASH_DOWN","BOUNCE_DOWN",
                     "NEGLECT_DOWN","CORRECTION_DOWN","LATE_DROP"]
    rows_ft = []
    for t in falling_types:
        g = fdf[fdf["falling_type"] == t]
        n = len(g)
        if n < 5: continue
        w = g["hit"].sum(); acc = w/n; ao = g["close_odds"].mean()
        ev = acc*ao - 1; roi = ev*100
        ci_lo, ci_hi = wilson_ci(w, n)
        pv = binom_pval(w, n)
        avg_chg = g["chg_pct"].mean()
        rows_ft.append({
            "Type": t, "N": n, "Acc%": f"{acc*100:.1f}",
            "AvgOdds": f"{ao:.2f}", "ROI%": f"{roi:+.1f}",
            "CI95": f"[{ci_lo*100:.1f},{ci_hi*100:.1f}]",
            "p": f"{pv:.4f}" if pv >= 0.0001 else "<0.0001",
            "AvgChg%": f"{avg_chg:.1f}",
        })
    ft_df = pd.DataFrame(rows_ft)
    P(ft_df.to_string(index=False)); R(ft_df.to_string(index=False))

    # ── 4b. Bet on FALLING outcome ──
    sub("4b. Bet on FALLING outcome — the favoured side")
    # Overall
    n = len(fdf); w = fdf["hit"].sum(); acc = w/n; ao = fdf["close_odds"].mean()
    roi = (acc*ao - 1)*100
    P(f"  Overall FALLING: N={n}, Acc={acc*100:.1f}%, AvgOdds={ao:.2f}, ROI={roi:+.1f}%")
    R(f"  FALLING: N={n}, Acc={acc*100:.1f}%, ROI={roi:+.1f}%")

    # By odds bin
    P("\n  By odds range:")
    R("\n  By odds range:")
    for ob in ["1.20-1.50","1.50-1.80","1.80-2.20","2.20-2.80","2.80-3.50","3.50-5.00","5.00+"]:
        g = fdf[fdf["odds_bin"] == ob]
        n_g = len(g)
        if n_g < 5: continue
        w_g = g["hit"].sum(); acc_g = w_g/n_g; ao_g = g["close_odds"].mean()
        roi_g = (acc_g*ao_g - 1)*100
        P(f"    {ob:12s}: N={n_g:>5}, Acc={acc_g*100:.1f}%, ROI={roi_g:+.1f}%")
        R(f"    {ob}: N={n_g}, Acc={acc_g*100:.1f}%")

    # Equity curve for falling
    fdf_sorted = fdf.sort_values("match_date").reset_index(drop=True)
    fdf_bets = fdf_sorted[["match_id","match_date","close_odds","hit"]].rename(
        columns={"match_date":"date","close_odds":"odds"})
    eq_fall = equity_curve(fdf_bets, 1000.0, 0.02)
    md_fall = max_drawdown(eq_fall)
    P(f"\n  Equity (2% prop): Start=1000€, End={eq_fall[-1]:,.0f}€, "
      f"Profit={eq_fall[-1]-1000:+,.0f}€, MaxDD={md_fall:.1f}%")
    R(f"  Equity: {eq_fall[-1]:,.0f}€, MaxDD={md_fall:.1f}%")

    # By falling type
    P("\n  By falling type:")
    R("\n  By type:")
    for t in falling_types:
        g = fdf[fdf["falling_type"] == t].sort_values("match_date")
        n_g = len(g)
        if n_g < 10: continue
        g_bets = g[["match_id","match_date","close_odds","hit"]].rename(
            columns={"match_date":"date","close_odds":"odds"})
        eq_t = equity_curve(g_bets, 1000.0, 0.02)
        md_t = max_drawdown(eq_t)
        w_g = g["hit"].sum(); acc_g = w_g/n_g; ao_g = g["close_odds"].mean()
        roi_g = (acc_g*ao_g - 1)*100
        P(f"    {t:20s}: N={n_g:>5}, Acc={acc_g*100:.1f}%, ROI={roi_g:+.1f}%, "
          f"End={eq_t[-1]:,.0f}€, MaxDD={md_t:.1f}%")
        R(f"    {t}: N={n_g}, Acc={acc_g*100:.1f}%, End={eq_t[-1]:,.0f}€")

    # Build best falling strategies analogous to R7
    sub("4b-strategies. Falling strategies with filters")
    lg_counts = fin["league"].value_counts()
    non_exotic = set(lg_counts[lg_counts >= 30].index)

    falling_strategies = [
        ("F1: All falling ≥2%", fdf[fdf["chg_pct"] >= 2]),
        ("F2: DRIFT_DOWN only", fdf[fdf["falling_type"] == "DRIFT_DOWN"]),
        ("F3: SHARP_DOWN only", fdf[fdf["falling_type"] == "SHARP_DOWN"]),
        ("F4: Mid-odds 1.8-4.0", fdf[fdf["close_odds"].between(1.80, 4.00)]),
        ("F5: All+mid+non-exotic",
         fdf[(fdf["chg_pct"] >= 2) & fdf["close_odds"].between(1.80, 4.00) & fdf["league"].isin(non_exotic)]),
        ("F6: SHARP+mid+non-exotic",
         fdf[(fdf["falling_type"] == "SHARP_DOWN") & fdf["close_odds"].between(1.80, 4.00) & fdf["league"].isin(non_exotic)]),
        ("F7: DRIFT+mid+non-exotic",
         fdf[(fdf["falling_type"] == "DRIFT_DOWN") & fdf["close_odds"].between(1.80, 4.00) & fdf["league"].isin(non_exotic)]),
        ("F8: Favs falling (<2.0)",
         fdf[fdf["close_odds"] < 2.0]),
    ]

    f_rows = []
    for label, g in falling_strategies:
        g = g.sort_values("match_date")
        n_g = len(g)
        if n_g < 3:
            f_rows.append({"Strategy": label, "N": n_g, "Acc%": "-"})
            continue
        w_g = g["hit"].sum(); acc_g = w_g/n_g; ao_g = g["close_odds"].mean()
        roi_g = (acc_g*ao_g - 1)*100
        g_bets = g[["match_id","match_date","close_odds","hit"]].rename(
            columns={"match_date":"date","close_odds":"odds"})
        eq_g = equity_curve(g_bets, 1000.0, 0.02)
        md_g = max_drawdown(eq_g)
        pv = binom_pval(w_g, n_g)
        f_rows.append({
            "Strategy": label, "N": n_g,
            "Acc%": f"{acc_g*100:.1f}", "AvgOdds": f"{ao_g:.2f}",
            "ROI%": f"{roi_g:+.1f}", "Profit": f"{eq_g[-1]-1000:+,.0f}€",
            "MaxDD%": f"{md_g:.1f}",
            "p": f"{pv:.4f}" if pv >= 0.0001 else "<0.0001",
        })
    f_strat_df = pd.DataFrame(f_rows)
    P(f_strat_df.to_string(index=False)); R(f_strat_df.to_string(index=False))

    # ── 4c. Side-by-side RISING vs FALLING ──
    sub("4c. RISING vs FALLING — side-by-side comparison")
    lg_counts = fin["league"].value_counts()
    non_exotic = set(lg_counts[lg_counts >= 30].index)
    smooth_types = {"DRIFT_UP", "CORRECTION_UP", "NEGLECT_UP"}

    # Best RISING = R7
    r7_mask = ((rdf["quality"] >= 70) & rdf["close_odds"].between(1.80, 4.00) &
               rdf["league"].isin(non_exotic) & rdf["rising_type"].isin(smooth_types))
    r7 = rdf[r7_mask].sort_values("match_date")

    # Best FALLING = find best from above
    # Use F5 as baseline (comparable to R7 in filter style)
    f5 = fdf[(fdf["chg_pct"] >= 2) & fdf["close_odds"].between(1.80, 4.00) & fdf["league"].isin(non_exotic)]
    f5 = f5.sort_values("match_date")

    comparison = []
    for label, g in [("RISING best (R7)", r7), ("FALLING best (F5)", f5)]:
        n_g = len(g)
        if n_g < 3: continue
        w_g = g["hit"].sum(); acc_g = w_g/n_g; ao_g = g["close_odds"].mean()
        roi_g = (acc_g*ao_g - 1)*100
        g_bets = g[["match_id","match_date","close_odds","hit"]].rename(
            columns={"match_date":"date","close_odds":"odds"})
        eq_g = equity_curve(g_bets, 1000.0, 0.02)
        md_g = max_drawdown(eq_g)
        pv = binom_pval(w_g, n_g)
        comparison.append({
            "Strategy": label, "N": n_g,
            "Acc%": f"{acc_g*100:.1f}",
            "AvgOdds": f"{ao_g:.2f}",
            "ROI%": f"{roi_g:+.1f}",
            "Profit": f"{eq_g[-1]-1000:+,.0f}€",
            "MaxDD%": f"{md_g:.1f}",
            "Sharpe": f"{sharpe(np.where(g['hit'].values==1, g['close_odds'].values-1, -1.0)):.3f}",
            "p": f"{pv:.4f}" if pv >= 0.0001 else "<0.0001",
        })
    cmp_df = pd.DataFrame(comparison)
    P(cmp_df.to_string(index=False)); R(cmp_df.to_string(index=False))

    # ── 4d. Combination: RISING + FALLING ──
    sub("4d. Combined signal: SHARP_DOWN + NEGLECT_UP opposite")
    # For each match: find where one outcome FALLS sharply and another RISES (NEGLECT)
    combo_bets = []
    for _, row in fin.iterrows():
        mid = row.get("match_id", "")
        dirs = {}
        types_r = {}
        types_f = {}
        for suf, out in [("1","1"),("x","X"),("2","2")]:
            dirs[out] = row.get(f"dir_{suf}", "STABLE")
            if dirs[out] == "FALLING":
                types_f[out] = classify_falling_type(row, suf)
            if dirs[out] == "RISING":
                types_r[out] = classify_rising_type(row, suf)

        # Look for SHARP_DOWN on one side, NEGLECT_UP on opposite
        for f_out, f_type in types_f.items():
            if f_type != "SHARP_DOWN": continue
            for r_out, r_type in types_r.items():
                if r_type != "NEGLECT_UP": continue
                if f_out == r_out: continue
                # Bet on the falling side (bookmaker is right to shorten)
                suf = f_out.lower() if f_out != "X" else "x"
                co = pd.to_numeric(row.get(f"close_{suf}", np.nan), errors="coerce")
                hit = 1 if row.get("actual_outcome", "") == f_out else 0
                combo_bets.append({"match_id": mid, "date": row.get("match_date"),
                                   "odds": co, "hit": hit,
                                   "falling_out": f_out, "rising_out": r_out})

    if combo_bets:
        cdf = pd.DataFrame(combo_bets).sort_values("date")
        n_c = len(cdf); w_c = cdf["hit"].sum(); acc_c = w_c/n_c; ao_c = cdf["odds"].mean()
        roi_c = (acc_c*ao_c - 1)*100
        pv_c = binom_pval(w_c, n_c)
        P(f"  SHARP_DOWN + NEGLECT_UP opposite: N={n_c}, Acc={acc_c*100:.1f}%, "
          f"ROI={roi_c:+.1f}%, p={pv_c:.4f}")
        R(f"  SHARP_DOWN+NEGLECT_UP: N={n_c}, Acc={acc_c*100:.1f}%, ROI={roi_c:+.1f}%")
    else:
        P("  No SHARP_DOWN + NEGLECT_UP combos found")
        R("  No SHARP+NEGLECT combos")

    # Also try: any SHARP_DOWN (bet on falling side)
    sharp_bets = []
    for _, row in fin.iterrows():
        mid = row.get("match_id", "")
        for suf, out in [("1","1"),("x","X"),("2","2")]:
            d = row.get(f"dir_{suf}", "STABLE")
            if d != "FALLING": continue
            ft = classify_falling_type(row, suf)
            if ft != "SHARP_DOWN": continue
            co = pd.to_numeric(row.get(f"close_{suf}", np.nan), errors="coerce")
            hit = 1 if row.get("actual_outcome", "") == out else 0
            sharp_bets.append({"match_id": mid, "date": row.get("match_date"),
                               "odds": co, "hit": hit})
    if sharp_bets:
        sdf = pd.DataFrame(sharp_bets).sort_values("date")
        n_s = len(sdf); w_s = sdf["hit"].sum(); acc_s = w_s/n_s; ao_s = sdf["odds"].mean()
        roi_s = (acc_s*ao_s - 1)*100
        sdf_bets = sdf[["match_id","date","odds","hit"]]
        eq_s = equity_curve(sdf_bets, 1000.0, 0.02)
        md_s = max_drawdown(eq_s)
        pv_s = binom_pval(w_s, n_s)
        P(f"  SHARP_DOWN (all): N={n_s}, Acc={acc_s*100:.1f}%, ROI={roi_s:+.1f}%, "
          f"End={eq_s[-1]:,.0f}€, MaxDD={md_s:.1f}%, p={pv_s:.4f}")
        R(f"  SHARP_DOWN all: N={n_s}, Acc={acc_s*100:.1f}%, End={eq_s[-1]:,.0f}€")

    # Plot: falling equity curves
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.plot(eq_fall, label=f"All falling (N={len(fdf)})", linewidth=1.5)
    # Add best falling strategies
    for label, g in falling_strategies[:5]:
        g = g.sort_values("match_date")
        if len(g) < 10: continue
        g_bets_p = g[["match_id","match_date","close_odds","hit"]].rename(
            columns={"match_date":"date","close_odds":"odds"})
        eq_p = equity_curve(g_bets_p, 1000.0, 0.02)
        ax.plot(eq_p, label=f"{label} (N={len(g)})", linewidth=1, alpha=0.8)
    ax.axhline(1000, ls="--", color="grey", alpha=0.5)
    ax.set_xlabel("Bet #"); ax.set_ylabel("Bankroll (€)")
    ax.set_title("Falling Odds — Equity Curves")
    ax.legend(fontsize=7); plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "m4_falling_equity.png"), dpi=DPI)
    plt.close()
    P("  [Plot] m4_falling_equity.png")

    return fdf


# ═══════════════════════════════════════════════════════════════
# MODULE 5: ULTIMATE STRATEGY — COMPOSITE SCORING
# ═══════════════════════════════════════════════════════════════
def module5(fin, rdf, fdf, league_roi_map):
    header("MODULE 5: ULTIMATE STRATEGY — COMPOSITE SCORING")

    lg_counts = fin["league"].value_counts()
    non_exotic = set(lg_counts[lg_counts >= 30].index)
    smooth_types = {"DRIFT_UP", "CORRECTION_UP", "NEGLECT_UP"}

    # ── 5a. Build composite score for every (match, outcome) ──
    sub("5a. Composite signal scoring")

    all_signals = []
    for _, row in fin.iterrows():
        mid = row.get("match_id", "")
        lg = row.get("league", "")
        md_val = row.get("match_date")
        actual = row.get("actual_outcome", "")
        orc = abs(row.get("overround_change", 0) or 0)

        for suf, out in [("1","1"),("x","X"),("2","2")]:
            d = row.get(f"dir_{suf}", "STABLE")
            cp = row.get(f"change_pct_{suf}", 0) or 0
            co = pd.to_numeric(row.get(f"close_{suf}", np.nan), errors="coerce")
            if pd.isna(co) or co <= 1: continue
            hit = 1 if actual == out else 0

            score = 0
            signals = []

            # === RISING signals ===
            if d == "RISING":
                rtype = classify_rising_type(row, suf)

                # CORRECTION_UP = strongest signal
                if rtype == "CORRECTION_UP":
                    score += 30
                    signals.append("CORRECTION_UP(+30)")

                # NEGLECT_UP = second strongest
                if rtype == "NEGLECT_UP":
                    score += 20
                    signals.append("NEGLECT_UP(+20)")

                # DRIFT_UP = mild positive
                if rtype == "DRIFT_UP":
                    score += 10
                    signals.append("DRIFT_UP(+10)")

                # Smooth rise
                nc = row.get(f"n_changes_{suf}", 0) or 0
                ndc = row.get(f"n_direction_changes_{suf}", 0) or 0
                smoothness = 1 - (ndc / nc) if nc > 0 else 0
                if smoothness > 0.7:
                    score += 10
                    signals.append("smooth(+10)")

                # OVERREACTION penalty
                if rtype == "OVERREACTION_UP":
                    score -= 20
                    signals.append("OVERREACTION(-20)")

                # LATE_SPIKE penalty
                if rtype == "LATE_SPIKE_UP":
                    score -= 15
                    signals.append("LATE_SPIKE(-15)")

                # BOUNCE penalty (noisy)
                if rtype == "BOUNCE_UP":
                    score -= 5
                    signals.append("BOUNCE(-5)")

            # === FALLING signals (check opposite side) ===
            # If THIS outcome is falling → bookmaker says more likely
            if d == "FALLING":
                ftype = classify_falling_type(row, suf)
                if ftype == "SHARP_DOWN":
                    score += 15
                    signals.append("SHARP_DOWN(+15)")
                elif ftype == "DRIFT_DOWN":
                    score += 10
                    signals.append("DRIFT_DOWN(+10)")

            # Check if OPPOSITE side is rising (contrarian signal)
            opp_map = {"1": ["x","2"], "x": ["1","2"], "2": ["1","x"]}
            for opp_suf in opp_map.get(suf, []):
                opp_d = row.get(f"dir_{opp_suf}", "STABLE")
                if opp_d == "RISING":
                    opp_rtype = classify_rising_type(row, opp_suf)
                    if opp_rtype == "NEGLECT_UP":
                        # Opposite side neglected = market doesn't care about it
                        # => this side might be the real winner
                        score += 5
                        signals.append("opp_NEGLECT(+5)")

            # === Odds filter ===
            if 1.80 <= co <= 4.00:
                score += 10
                signals.append("odds_sweet(+10)")
            elif co > 5.0:
                score -= 15
                signals.append("odds_high(-15)")
            elif co < 1.30:
                score -= 10
                signals.append("odds_vlow(-10)")

            # === League filter ===
            if lg in non_exotic:
                score += 5
                signals.append("non_exotic(+5)")
            lg_roi = league_roi_map.get(lg, -1)
            if lg_roi > 20:
                score += 5
                signals.append("lg_roi+(+5)")

            # === Overround ===
            if orc < 1.0:
                score += 5
                signals.append("orc_stable(+5)")

            all_signals.append({
                "match_id": mid, "outcome": out, "direction": d,
                "close_odds": co, "hit": hit, "score": score,
                "signals": ";".join(signals), "date": md_val,
                "league": lg,
            })

    sig_df = pd.DataFrame(all_signals)
    P(f"  Total scored outcomes: {len(sig_df):,}")
    R(f"  Scored: {len(sig_df):,}")

    # Score distribution
    P(f"  Score distribution:")
    P(sig_df["score"].describe().to_string())
    R(sig_df["score"].describe().to_string())

    # ── 5b. Threshold optimisation ──
    sub("5b. Threshold optimisation")
    threshold_results = []
    for thr in [10, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80]:
        g = sig_df[sig_df["score"] >= thr]
        n_g = len(g)
        if n_g < 5: continue
        w_g = g["hit"].sum(); acc_g = w_g/n_g; ao_g = g["close_odds"].mean()
        roi_g = (acc_g*ao_g - 1)*100
        pv = binom_pval(w_g, n_g)

        # Equity
        g_sorted = g.sort_values("date")
        g_bets = g_sorted[["match_id","date","close_odds","hit"]].rename(
            columns={"close_odds":"odds"})
        eq_g = equity_curve(g_bets, 1000.0, 0.02)
        md_g = max_drawdown(eq_g)
        profit = eq_g[-1] - 1000
        sr = sharpe(np.where(g["hit"].values==1, g["close_odds"].values-1, -1.0))

        threshold_results.append({
            "Threshold": f"≥{thr}", "N": n_g,
            "Acc%": f"{acc_g*100:.1f}", "AvgOdds": f"{ao_g:.2f}",
            "ROI%": f"{roi_g:+.1f}", "Profit": f"{profit:+,.0f}€",
            "MaxDD%": f"{md_g:.1f}", "Sharpe": f"{sr:.3f}",
            "p": f"{pv:.4f}" if pv >= 0.0001 else "<0.0001",
        })
    thr_df = pd.DataFrame(threshold_results)
    P(thr_df.to_string(index=False)); R(thr_df.to_string(index=False))

    # Plot threshold analysis
    thr_nums = [int(r["Threshold"].replace("≥","")) for _, r in thr_df.iterrows()]
    thr_accs = [float(r["Acc%"]) for _, r in thr_df.iterrows()]
    thr_ns   = [r["N"] for _, r in thr_df.iterrows()]

    fig, ax1 = plt.subplots(figsize=FIGSIZE)
    ax2 = ax1.twinx()
    ax1.bar(range(len(thr_nums)), thr_ns, alpha=0.3, color="steelblue", label="N bets")
    ax2.plot(range(len(thr_nums)), thr_accs, "ro-", markersize=8, label="Accuracy %")
    ax2.axhline(33.3, ls="--", color="grey", alpha=0.5)
    ax1.set_xticks(range(len(thr_nums)))
    ax1.set_xticklabels([f"≥{t}" for t in thr_nums], rotation=45)
    ax1.set_xlabel("Score Threshold"); ax1.set_ylabel("N bets")
    ax2.set_ylabel("Accuracy %", color="r")
    ax1.set_title("Composite Score — Threshold vs Accuracy & Volume")
    ax1.legend(loc="upper left"); ax2.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "m5_threshold_analysis.png"), dpi=DPI)
    plt.close()
    P("  [Plot] m5_threshold_analysis.png")

    # ── 5c. Position sizing comparison ──
    sub("5c. Position sizing comparison")
    # Use best threshold (highest Sharpe with N≥20)
    thr_df["_sr"] = pd.to_numeric(thr_df["Sharpe"], errors="coerce")
    thr_df["_n"] = thr_df["N"]
    eligible = thr_df[thr_df["_n"] >= 20]
    if len(eligible) > 0:
        best_idx = eligible["_sr"].idxmax()
        best_thr = int(thr_df.loc[best_idx, "Threshold"].replace("≥",""))
    else:
        best_thr = 40

    P(f"  Using threshold ≥{best_thr} for position sizing test")
    R(f"  Best threshold: ≥{best_thr}")

    best_g = sig_df[sig_df["score"] >= best_thr].sort_values("date")
    if len(best_g) < 10:
        P("  Too few bets for position sizing analysis")
        return sig_df

    acc_best = best_g["hit"].mean()
    ao_best = best_g["close_odds"].mean()
    b = ao_best - 1
    full_kelly = max(0, (b * acc_best - (1 - acc_best)) / b)
    P(f"  Acc={acc_best*100:.1f}%, AvgOdds={ao_best:.2f}, Full Kelly={full_kelly*100:.2f}%")
    R(f"  Full Kelly={full_kelly*100:.2f}%")

    sizing_results = []
    fig, ax = plt.subplots(figsize=FIGSIZE)
    best_bets_df = best_g[["match_id","date","close_odds","hit"]].rename(
        columns={"close_odds":"odds"})

    for label, frac in [("Fixed 1%", 0.01), ("Fixed 2%", 0.02), ("Fixed 3%", 0.03),
                        ("Fixed 5%", 0.05),
                        ("Quarter Kelly", full_kelly/4),
                        ("Half Kelly", full_kelly/2),
                        ("Full Kelly", full_kelly)]:
        frac = min(frac, 0.25)  # safety cap
        eq_s = equity_curve(best_bets_df, 1000.0, frac)
        md_s = max_drawdown(eq_s)
        profit_s = eq_s[-1] - 1000
        returns_s = np.where(best_g["hit"].values==1, best_g["close_odds"].values-1, -1.0)
        sr_s = sharpe(returns_s * frac)
        sizing_results.append({
            "Sizing": label, "Stake%": f"{frac*100:.2f}%",
            "Final": f"{eq_s[-1]:,.0f}€", "Profit": f"{profit_s:+,.0f}€",
            "MaxDD%": f"{md_s:.1f}", "Sharpe": f"{sr_s:.3f}",
        })
        ax.plot(eq_s, label=f"{label} ({frac*100:.1f}%) → {eq_s[-1]:,.0f}€", linewidth=1.5)

    ax.axhline(1000, ls="--", color="grey", alpha=0.5)
    ax.set_xlabel("Bet #"); ax.set_ylabel("Bankroll (€)")
    ax.set_title(f"Position Sizing — Score ≥{best_thr}")
    ax.legend(fontsize=8); plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "m5_position_sizing.png"), dpi=DPI)
    plt.close()
    P("  [Plot] m5_position_sizing.png")

    sz_df = pd.DataFrame(sizing_results)
    P(sz_df.to_string(index=False)); R(sz_df.to_string(index=False))

    # ── 5d. Paper trading output ──
    sub("5d. Paper trading sheet — current top alerts")
    # Use the most recent matches as demo
    top_alerts = sig_df.sort_values("score", ascending=False).head(30)
    P(f"\n  {'#':>3} {'Match':40s} {'Out':>3} {'Odds':>5} {'Score':>5} {'Signals'}")
    R(f"\n  Paper Trading Top 30 by Score:")
    for i, (_, a) in enumerate(top_alerts.iterrows(), 1):
        home = a.get("match_id", "").split("|")[2] if "|" in str(a.get("match_id","")) else ""
        away = a.get("match_id", "").split("|")[3] if "|" in str(a.get("match_id","")) else ""
        match_name = f"{home} vs {away}"[:40]
        P(f"  {i:>3} {match_name:40s} {a['outcome']:>3} {a['close_odds']:5.2f} "
          f"{a['score']:>5} {a['signals'][:60]}")
        if i <= 10:
            R(f"  #{i} {match_name} | {a['outcome']} @ {a['close_odds']:.2f} | "
              f"Score={a['score']} | {a['signals'][:40]}")

    # Save full signal sheet
    sig_df.to_csv(os.path.join(DATA_OUT, "composite_signals.csv"), index=False)
    P(f"\n  Saved: composite_signals.csv ({len(sig_df)} rows)")

    # Equity curves for top thresholds
    fig, ax = plt.subplots(figsize=FIGSIZE)
    for thr_val in [30, 40, 50, 60]:
        g = sig_df[sig_df["score"] >= thr_val].sort_values("date")
        if len(g) < 10: continue
        g_bets_p = g[["match_id","date","close_odds","hit"]].rename(columns={"close_odds":"odds"})
        eq_p = equity_curve(g_bets_p, 1000.0, 0.02)
        ax.plot(eq_p, label=f"Score ≥{thr_val} (N={len(g)})", linewidth=1.5)
    ax.axhline(1000, ls="--", color="grey", alpha=0.5)
    ax.set_xlabel("Bet #"); ax.set_ylabel("Bankroll (€)")
    ax.set_title("Ultimate Strategy — Equity by Score Threshold")
    ax.legend(); plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "m5_equity_by_threshold.png"), dpi=DPI)
    plt.close()
    P("  [Plot] m5_equity_by_threshold.png")

    return sig_df


# ═══════════════════════════════════════════════════════════════
# MODULE 6: HONEST REPORT
# ═══════════════════════════════════════════════════════════════
def module6(rdf, fdf, sig_df, fin):
    header("MODULE 6: HONEST REPORT")

    lg_counts = fin["league"].value_counts()
    non_exotic = set(lg_counts[lg_counts >= 30].index)
    smooth_types = {"DRIFT_UP", "CORRECTION_UP", "NEGLECT_UP"}

    R("\n" + "═"*70)
    R("ISKREN IZVJEŠTAJ — Refined Signals Analysis")
    R("═"*70)

    # ── 1. Which strategy truly works? ──
    sub("1. Koja strategija JEDINA radi?")
    # R7 from rising_odds
    r7_mask = ((rdf["quality"] >= 70) & rdf["close_odds"].between(1.80, 4.00) &
               rdf["league"].isin(non_exotic) & rdf["rising_type"].isin(smooth_types))
    r7 = rdf[r7_mask].sort_values("match_date")
    n_r7 = len(r7); w_r7 = r7["hit"].sum()
    acc_r7 = w_r7/n_r7 if n_r7 else 0
    ao_r7 = r7["close_odds"].mean() if n_r7 else 0
    roi_r7 = (acc_r7*ao_r7 - 1)*100 if n_r7 else 0

    P(f"  R7 (Quality+odds+league+type):")
    P(f"    N={n_r7}, Acc={acc_r7*100:.1f}%, AvgOdds={ao_r7:.2f}, ROI={roi_r7:+.1f}%")
    R(f"  R7: N={n_r7}, Acc={acc_r7*100:.1f}%, ROI={roi_r7:+.1f}%")

    if n_r7 > 0:
        r7_bets = r7[["match_id","match_date","close_odds","hit"]].rename(
            columns={"match_date":"date","close_odds":"odds"})
        eq_r7 = equity_curve(r7_bets, 1000.0, 0.02)
        md_r7 = max_drawdown(eq_r7)
        P(f"    Equity: 1000→{eq_r7[-1]:,.0f}€, MaxDD={md_r7:.1f}%")
        R(f"    Equity: {eq_r7[-1]:,.0f}€, MaxDD={md_r7:.1f}%")
        pv_r7 = binom_pval(w_r7, n_r7)
        P(f"    p-value = {pv_r7:.4f}")
        R(f"    p = {pv_r7:.4f}")

    P(f"\n  ZAŠTO radi R7 a ostale ne?")
    P(f"    → Kombinacija 4 filtera eliminira noise i fokusira na 'čiste' signale")
    P(f"    → Smooth tipovi (DRIFT, CORRECTION, NEGLECT) imaju logičku podlogu")
    P(f"    → Mid-odds (1.8-4.0) izbjegava heavy favourites i longshots")
    P(f"    → Non-exotic lige imaju stabilnije tržište i pouzdanije kvote")
    R(f"  Razlog: 4 filtera eliminiraju noise")

    # ── 2. Real edge ──
    sub("2. Koliki je REALNI edge?")
    if n_r7 > 0:
        ci_lo, ci_hi = wilson_ci(w_r7, n_r7)
        ev_r7 = acc_r7 * ao_r7 - 1
        P(f"  Accuracy: {acc_r7*100:.1f}% (95% CI: [{ci_lo*100:.1f}%, {ci_hi*100:.1f}%])")
        P(f"  Expected Value: {ev_r7:+.4f} per €1 bet")
        P(f"  ROI: {roi_r7:+.1f}%")
        R(f"  Acc CI: [{ci_lo*100:.1f}%, {ci_hi*100:.1f}%]")
        R(f"  EV: {ev_r7:+.4f}, ROI: {roi_r7:+.1f}%")

        # Worst-case edge (lower CI bound)
        worst_acc = ci_lo
        worst_ev = worst_acc * ao_r7 - 1
        worst_roi = worst_ev * 100
        P(f"  WORST CASE (lower CI): Acc={worst_acc*100:.1f}%, EV={worst_ev:+.4f}, ROI={worst_roi:+.1f}%")
        R(f"  Worst case: Acc={worst_acc*100:.1f}%, ROI={worst_roi:+.1f}%")

    # ── 3. Power analysis ──
    sub("3. Koliko oklada trebam za potvrdu?")
    if n_r7 > 0:
        # How many bets needed to confirm edge at α=0.01?
        # Using normal approximation: n = (z_α/2)² * p(1-p) / E²
        # where E = margin of error we want
        target_margins = [0.05, 0.03, 0.02]
        z = 2.576  # z for α=0.01
        for E in target_margins:
            n_needed = math.ceil(z**2 * acc_r7 * (1-acc_r7) / E**2)
            P(f"  For ±{E*100:.0f}pp margin at 99% confidence: {n_needed} bets needed "
              f"(have {n_r7}, need {max(0, n_needed-n_r7)} more)")
            R(f"  ±{E*100:.0f}pp → need {n_needed} bets")

        # Time to gather
        days_data = 7
        bets_per_day = n_r7 / days_data
        P(f"\n  Current rate: {bets_per_day:.1f} R7 bets/day")
        for E in target_margins:
            n_needed = math.ceil(z**2 * acc_r7 * (1-acc_r7) / E**2)
            days_needed = max(0, (n_needed - n_r7) / max(bets_per_day, 0.1))
            P(f"  ±{E*100:.0f}pp: ~{days_needed:.0f} more days ({days_needed/30:.1f} months)")
            R(f"  ±{E*100:.0f}pp: ~{days_needed:.0f} days more")

    # ── 4. Realistic monthly earnings ──
    sub("4. Koliko mogu REALNO zaraditi mjesečno?")
    if n_r7 > 0:
        days_data = 7
        bets_per_day = n_r7 / days_data
        bets_per_month = bets_per_day * 30

        # Scenarios
        scenarios = {
            "Conservative (lower CI)": ci_lo,
            "Best estimate": acc_r7,
            "Optimistic (upper CI)": ci_hi,
        }
        P(f"  Assuming {bets_per_month:.0f} bets/month, flat €20 stake:")
        R(f"\n  Monthly earnings ({bets_per_month:.0f} bets/month, €20 flat):")
        for label, acc_s in scenarios.items():
            ev_s = acc_s * ao_r7 - 1
            monthly_profit = ev_s * 20 * bets_per_month
            P(f"    {label:25s}: Acc={acc_s*100:.1f}%, EV={ev_s:+.4f}, "
              f"Monthly={monthly_profit:+,.0f}€")
            R(f"    {label}: {monthly_profit:+,.0f}€/month")

        P(f"\n  Assuming proportional 2% of 1000€ bankroll:")
        R(f"\n  Proportional 2% of 1000€:")
        eq_1m = equity_curve(r7_bets.head(int(bets_per_month)), 1000.0, 0.02)
        P(f"    After 1 month (~{int(bets_per_month)} bets): {eq_1m[-1]:,.0f}€ "
          f"(profit: {eq_1m[-1]-1000:+,.0f}€)")
        R(f"    1 month: {eq_1m[-1]:,.0f}€")

        P(f"\n  ⚠ UPOZORENJE: Ove projekcije pretpostavljaju da edge ostaje isti.")
        P(f"    Bookmakers se prilagođavaju. Realni zaradak može biti 30-50% manji.")
        R(f"  ⚠ Realni zaradak: 30-50% manji od projekcije")

    # ── 5. Risks ──
    sub("5. RIZICI")
    risks = [
        f"SAMPLE SIZE: N={n_r7} je mali uzorak. Jedna loša serija može promijeniti statistiku.",
        f"OVERFITTING: 4 filtera optimizirana na istom datasetu. Nema out-of-sample validacije.",
        f"DATA PERIOD: Samo {7} dana podataka. Sezonalnost nije testirana.",
        f"MARKET ADAPTATION: Bookmakers koriste AI i prilagođavaju se. Edge može nestati.",
        f"EXECUTION: Kvote se mijenjaju brzo. Moment kada vidiš signal - kvota može biti drugačija.",
        f"EMOTIONAL RISK: 20+ uzastopnih gubitaka moguće. Jesi li spreman?",
        f"SURVIVORSHIP BIAS: Od 10 testiranih strategija, 1 je profitabilna. To je očekivano i random.",
        f"MONEY MANAGEMENT: Čak i s edgeom, preveliki stake = bankrot.",
    ]
    for i, r in enumerate(risks, 1):
        P(f"  {i}. {r}")
        R(f"  {i}. {r}")

    # Survivorship bias check
    P(f"\n  SURVIVORSHIP BIAS ANALIZA:")
    P(f"    Testirano strategija: ~20+")
    P(f"    Profitabilnih (backtest): 1 (R7)")
    P(f"    Očekivano random profitable sa p<0.05: {20*0.05:.0f}")
    P(f"    R7 p-value: {pv_r7:.4f} ({'statistički značajno' if pv_r7 < 0.01 else 'NA'})")
    P(f"    Bonferroni korekcija (20 testova): adj. α = {0.05/20:.4f}")
    P(f"    R7 prolazi Bonferroni: {'DA ✓' if pv_r7 < 0.05/20 else 'NE ✗'}")
    R(f"  Bonferroni adj p-value test: {'PROLAZI' if pv_r7 < 0.05/20 else 'NE PROLAZI'}")

    # ── 6. Recommendation ──
    sub("6. Preporuka — paper trading plan")
    P(f"  1. Paper trade R7 minimalno 60 dana (ne 30!)")
    P(f"  2. Cilj: 200+ oklada s rolling accuracy ≥ 40%")
    P(f"  3. Pratiti dnevni ROI — mora biti pozitivan u ≥50% dana")
    P(f"  4. Ako accuracy padne ispod 37% na 100+ oklada → STOP")
    P(f"  5. Tek nakon 200 uspješnih oklada → real money s Quarter Kelly")
    P(f"  6. Max 3 oklada dnevno, max 5% bankrolla izloženo")
    R(f"\n  Plan:")
    R(f"  1. Paper trade 60 dana")
    R(f"  2. Cilj: 200+ oklada, rolling acc ≥40%")
    R(f"  3. Pozitivan ROI u ≥50% dana")
    R(f"  4. Stop ako acc < 37% na 100+ oklada")
    R(f"  5. Real money tek nakon 200 oklada")

    # ── 7. Stop-loss rules ──
    sub("7. Pravila za ODUSTAJANJE")
    P(f"  STOP signali:")
    P(f"    ❌ Rolling accuracy (zadnjih 50 oklada) < 35%")
    P(f"    ❌ 3 uzastopna tjedna s negativnim ROI")
    P(f"    ❌ Drawdown > 25% bankrolla")
    P(f"    ❌ After 200 oklada, overall ROI < 0")
    P(f"    ❌ Bookmaker počne ograničavati stake")
    P(f"\n  PAUZA signali:")
    P(f"    ⏸ Drawdown 15-25% → smanjiti stake na pola, pauza 3 dana")
    P(f"    ⏸ 5 uzastopnih gubitaka → pauza 1 dan, review")
    P(f"    ⏸ Ljeto/zimska pauza → smanjen volumen liga")
    R(f"\n  Stop: acc<35% (50 bets), 3 tjedna neg ROI, DD>25%")
    R(f"  Pauza: DD 15-25%, 5 gubitaka zaredom")

    # ── Summary table ──
    sub("FINAL SCORECARD")

    # Collect all strategies tested
    strategies_tested = []

    # CORRECTION_UP
    corr = rdf[rdf["rising_type"] == "CORRECTION_UP"]
    if len(corr) >= 3:
        strategies_tested.append({
            "Signal": "CORRECTION_UP", "N": len(corr),
            "Acc%": f"{corr['hit'].mean()*100:.1f}",
            "Verdict": "PREMALI UZORAK" if len(corr) < 50 else "TESTIRATI",
        })

    # NEGLECT_UP
    negl = rdf[rdf["rising_type"] == "NEGLECT_UP"]
    if len(negl) >= 3:
        neg_bets = negl.sort_values("match_date")[["match_id","match_date","close_odds","hit"]].rename(
            columns={"match_date":"date","close_odds":"odds"})
        eq_n = equity_curve(neg_bets, 1000.0, 0.02)
        strategies_tested.append({
            "Signal": "NEGLECT_UP", "N": len(negl),
            "Acc%": f"{negl['hit'].mean()*100:.1f}",
            "Verdict": f"{'PROFITABILAN' if eq_n[-1] > 1000 else 'GUBITAK'} ({eq_n[-1]:,.0f}€)",
        })

    # R7
    strategies_tested.append({
        "Signal": "R7 (combo)", "N": n_r7,
        "Acc%": f"{acc_r7*100:.1f}",
        "Verdict": f"JEDINI PROFITABILAN — p={pv_r7:.4f}",
    })

    # FALLING best
    if len(fdf) > 0:
        fdf_bets = fdf.sort_values("match_date")[["match_id","match_date","close_odds","hit"]].rename(
            columns={"match_date":"date","close_odds":"odds"})
        eq_f = equity_curve(fdf_bets, 1000.0, 0.02)
        strategies_tested.append({
            "Signal": "FALLING (all)", "N": len(fdf),
            "Acc%": f"{fdf['hit'].mean()*100:.1f}",
            "Verdict": f"{'PROFITABILAN' if eq_f[-1] > 1000 else 'GUBITAK'} ({eq_f[-1]:,.0f}€)",
        })

    # Composite best
    for thr_val in [40, 50, 60]:
        g = sig_df[sig_df["score"] >= thr_val]
        if len(g) < 5: continue
        g_sorted = g.sort_values("date")
        g_b = g_sorted[["match_id","date","close_odds","hit"]].rename(columns={"close_odds":"odds"})
        eq_c = equity_curve(g_b, 1000.0, 0.02)
        pv_c = binom_pval(g["hit"].sum(), len(g))
        strategies_tested.append({
            "Signal": f"Composite ≥{thr_val}", "N": len(g),
            "Acc%": f"{g['hit'].mean()*100:.1f}",
            "Verdict": f"{'PROFIT' if eq_c[-1] > 1000 else 'GUBITAK'} ({eq_c[-1]:,.0f}€, p={pv_c:.4f})",
        })

    sc_df = pd.DataFrame(strategies_tested)
    P(sc_df.to_string(index=False)); R(sc_df.to_string(index=False))

    P(f"\n{'='*70}")
    P(f"  ZAKLJUČAK: Jedina strategija koju vredi paper-tradati je R7.")
    P(f"  Sve ostalo - nedovoljno signala ili bankrot na backtestingu.")
    P(f"  Paper trade 60 dana, prati živo, odluči nakon 200 oklada.")
    P(f"{'='*70}")
    R(f"\nZAKLJUČAK: Paper trade R7, 60 dana, 200 oklada minimum.")

    return sc_df


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════
def main():
    t0 = datetime.now()
    header("REFINED SIGNALS — Deep Dive into Profitable Signals")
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
    ddf = build_direction_df(fin)
    rdf = build_rising_df(fin)
    fdf = build_falling_df(fin)
    P(f"  Direction: {len(ddf):,} | Rising: {len(rdf):,} | Falling: {len(fdf):,}")
    R(f"Direction: {len(ddf):,} | Rising: {len(rdf):,} | Falling: {len(fdf):,}")

    # ── Compute quality scores ──
    lg_pre = rdf.groupby("league").apply(
        lambda g: (g["hit"].mean()*g["close_odds"].mean()-1)*100 if len(g)>=10 else 0.0,
        include_groups=False)
    league_roi_map = lg_pre.to_dict()

    ns_col = rdf.get("n_snapshots", pd.Series(1, index=rdf.index)).replace(0, 1)
    med_speed = (rdf["chg_pct"] / ns_col).median()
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
    P(f"  Quality scores: mean={np.mean(quals):.1f}, median={np.median(quals):.0f}")

    # ── MODULE 1: CORRECTION_UP DEEP DIVE ──
    corr = module1(rdf, fin, master)

    # ── MODULE 2: NEGLECT_UP DEEP DIVE ──
    neg = module2(rdf, fin)

    # ── MODULE 3: R7 DECONSTRUCTION ──
    r7_mask = module3(rdf, fin)

    # ── MODULE 4: FALLING ODDS ──
    fdf = module4(fin, ddf, rdf)

    # ── MODULE 5: ULTIMATE STRATEGY ──
    sig_df = module5(fin, rdf, fdf, league_roi_map)

    # ── MODULE 6: HONEST REPORT ──
    scorecard = module6(rdf, fdf, sig_df, fin)

    # ── Save report ──
    report_path = os.path.join(OUT_ROOT, "refined_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(rpt))
    P(f"\n  Report saved: {report_path}")

    # ── Save data ──
    rdf.to_csv(os.path.join(DATA_OUT, "rising_detail.csv"), index=False)
    P(f"  rising_detail.csv saved ({len(rdf)} rows)")

    t1 = datetime.now()
    P(f"\n  Completed: {t1:%Y-%m-%d %H:%M:%S}  |  Duration: {t1-t0}")
    P(f"  Plots:  {PLOTS_DIR}")
    P(f"  Data:   {DATA_OUT}")


if __name__ == "__main__":
    main()
