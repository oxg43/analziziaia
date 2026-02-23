#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================
PAPER TRADING SYSTEM — Composite Score >=50 Strategy
================================================================
Production-ready CLI tool for paper trading the best signal
identified by refined_signals.py analysis.

Strategy: Composite Score >= 50
 - Backtest: N=238, Acc=45.8%, ROI=+27.7%, MaxDD=18.7%, p<0.0001

Usage:
  python trader.py --init               Full data load & cache
  python trader.py --scan               Show current alerts
  python trader.py --scan --watch       Auto-refresh every 3 min
  python trader.py --scan --add         Auto-add to trades.csv
  python trader.py --update             Update finished match results
  python trader.py --report             Daily dashboard
  python trader.py --report --weekly    Weekly validation report
================================================================
"""

import os, sys, glob, warnings, math, json, gc, time, pickle, shutil
import argparse
from datetime import datetime, timedelta
from collections import Counter

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", 60)
pd.set_option("display.width", 240)
pd.set_option("display.float_format", "{:.4f}".format)

# ═══════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════
DATA_DIR    = os.path.dirname(os.path.abspath(__file__))
OUT_ROOT    = os.path.join(DATA_DIR, "output", "paper_trades")
CACHE_DIR   = os.path.join(OUT_ROOT, "cache")
ALERTS_DIR  = os.path.join(OUT_ROOT, "alerts")
LOGS_DIR    = os.path.join(OUT_ROOT, "logs")
PLOTS_DIR   = os.path.join(OUT_ROOT, "plots")
TRADES_FILE = os.path.join(OUT_ROOT, "trades.csv")

for _d in (CACHE_DIR, ALERTS_DIR, LOGS_DIR, PLOTS_DIR):
    os.makedirs(_d, exist_ok=True)

# Strategy parameters
SCORE_THRESHOLD_A  = 50     # Account A: score >= 50
SCORE_THRESHOLD_B  = 55     # Account B: score >= 55
BANKROLL_START     = 1000.0
STAKE_PCT          = 0.02   # 2% proportional staking
FLAT_STAKE         = 20.0   # for ROI calculations
SCAN_INTERVAL_SEC  = 180    # 3 minutes for --watch
NULL_P             = 1/3    # 1X2 random baseline

# Stop-loss rules
STOP_RULES = {
    "max_drawdown_pct":     25,   # STOP if cumulative DD > 25%
    "pause_drawdown_pct":   15,   # PAUSE & review if DD > 15%
    "min_accuracy_50bets":  35,   # STOP if last-50 accuracy < 35%
    "max_consecutive_losses": 8,  # PAUSE after 8 straight losses
    "negative_weeks":        3,   # PAUSE after 3 consecutive -ROI weeks
    "min_bets_for_eval":    50,   # Need 50+ bets before enforcing rules
}

TRADES_COLUMNS = [
    "trade_id", "date", "time", "match_id", "home", "away",
    "league", "country", "predicted_outcome", "score_composite",
    "signal_type", "odds_at_signal", "stake_pct", "stake_eur",
    "account", "status", "actual_outcome", "actual_score",
    "profit_loss", "cumulative_pnl", "notes"
]


# ═══════════════════════════════════════════════════════════════
# UTILITIES
# ═══════════════════════════════════════════════════════════════
def P(msg="", flush=True):
    try:
        print(msg, flush=flush)
    except UnicodeEncodeError:
        print(msg.encode("ascii", "replace").decode(), flush=flush)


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


def kelly_fraction(acc, avg_odds):
    """Half-Kelly fraction for position sizing."""
    b = avg_odds - 1
    if b <= 0: return 0.0
    fk = (b * acc - (1 - acc)) / b
    return max(0, fk / 2)  # half-Kelly for safety


def equity_curve(bets_df, bankroll=1000.0, stake_pct=0.02):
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


def parse_match_id(mid):
    """Parse match_id like '2026-02-07|18:00|Arsenal|Chelsea' into dict."""
    parts = str(mid).split("|")
    if len(parts) >= 4:
        return {"date": parts[0], "kick_off": parts[1],
                "home": parts[2], "away": parts[3]}
    return {"date": "", "kick_off": "", "home": str(mid), "away": ""}


# ═══════════════════════════════════════════════════════════════
# DATA LOADING
# ═══════════════════════════════════════════════════════════════
def load_master():
    """Load all raw cycle CSV files into a single DataFrame."""
    P("\n  Loading raw cycle data...")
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
    master["kick_off_dt"] = (master["match_date"].dt.normalize()
                             + pd.to_timedelta(kh, unit="h")
                             + pd.to_timedelta(km, unit="m"))
    master.loc[master["match_date"].isna(), "kick_off_dt"] = pd.NaT
    master["time_to_ko_min"] = (
        (master["kick_off_dt"] - master["scraped_at"]).dt.total_seconds() / 60
    )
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
    """Load match_analysis_final.csv (pre-computed by odds_analysis.py)."""
    path = os.path.join(DATA_DIR, "output", "data", "match_analysis_final.csv")
    if not os.path.exists(path):
        P(f"  ERROR: {path} not found. Run odds_analysis.py first.")
        sys.exit(1)
    df = pd.read_csv(path)
    df["match_date"] = pd.to_datetime(df["match_date"], errors="coerce")
    for c in df.columns:
        if c.startswith(("open_", "close_", "change_", "volatility_",
                         "max_single_move_", "n_changes_", "n_direction_",
                         "overround_", "n_snapshots", "impl_prob_",
                         "odds_range_", "coeff_var_")):
            df[c] = pd.to_numeric(df[c], errors="coerce")
    P(f"  Loaded match_analysis_final.csv: {len(df)} matches "
      f"({(df['status']=='finished').sum()} finished, "
      f"{(df['status']=='upcoming').sum()} upcoming)")
    return df


def _parse_outcome(s):
    try:
        h, a = [int(x.strip()) for x in str(s).split("-")]
        return "1" if h > a else ("X" if h == a else "2")
    except Exception:
        return None


# ═══════════════════════════════════════════════════════════════
# ENRICHMENT — extend matches with raw-cycle details
# ═══════════════════════════════════════════════════════════════
def enrich_matches(match_df, master):
    """Enrich ALL matches (not just finished) with raw snapshot data."""
    P("\n  Enriching match data from raw snapshots...")
    mdf = match_df.copy()

    # Compute directions
    for s in ("1", "x", "2"):
        cp = f"change_pct_{s}"
        if cp in mdf.columns:
            mdf[f"dir_{s}"] = np.where(
                mdf[cp] > 0.5, "RISING",
                np.where(mdf[cp] < -0.5, "FALLING", "STABLE"))
        else:
            mdf[f"dir_{s}"] = "STABLE"

    # Get snapshot-level enrichment from master
    all_ids = set(mdf["match_id"].tolist())
    mf = master[master["match_id"].isin(all_ids)].copy()
    P(f"  Snapshot rows for enrichment: {len(mf):,}")

    if len(mf) == 0:
        for s in ("1", "x", "2"):
            mdf[f"late_conc_{s}"] = 0.5
            mdf[f"phase_biggest_move_{s}"] = "unknown"
            mdf[f"rise_start_phase_{s}"] = "unknown"
        return mdf

    for s in ("1", "x", "2"):
        mf[f"diff_{s}"] = mf.groupby("match_id")[f"odds_{s}"].diff().fillna(0)
        mf[f"abs_diff_{s}"] = mf[f"diff_{s}"].abs()

    # Late concentration
    mf["is_late"] = mf["time_to_ko_min"].between(-30, 30)
    late_agg = mf.groupby("match_id").apply(
        lambda g: pd.Series({
            **{f"late_abs_{s}": g.loc[g["is_late"], f"abs_diff_{s}"].sum()
               for s in ("1", "x", "2")},
            **{f"total_abs_{s}": g[f"abs_diff_{s}"].sum()
               for s in ("1", "x", "2")},
        }), include_groups=False).reset_index()
    for s in ("1", "x", "2"):
        late_agg[f"late_conc_{s}"] = np.where(
            late_agg[f"total_abs_{s}"] > 0,
            late_agg[f"late_abs_{s}"] / late_agg[f"total_abs_{s}"], 0.5)
    mdf = mdf.merge(
        late_agg[["match_id"] + [f"late_conc_{s}" for s in ("1", "x", "2")]],
        on="match_id", how="left", suffixes=("", "_y"))
    mdf = mdf[[c for c in mdf.columns if not c.endswith("_y")]]
    for s in ("1", "x", "2"):
        mdf[f"late_conc_{s}"] = mdf[f"late_conc_{s}"].fillna(0.5)

    # Phase of biggest move
    for s in ("1", "x", "2"):
        col = f"abs_diff_{s}"
        idx_max = mf.groupby("match_id")[col].idxmax()
        biggest = mf.loc[idx_max.dropna(), ["match_id", "phase"]].rename(
            columns={"phase": f"phase_biggest_move_{s}"})
        mdf = mdf.merge(biggest, on="match_id", how="left", suffixes=("", "_y"))
        mdf = mdf[[c for c in mdf.columns if not c.endswith("_y")]]
        mdf[f"phase_biggest_move_{s}"] = mdf[f"phase_biggest_move_{s}"].fillna("unknown")

    # Rise start phase
    for s in ("1", "x", "2"):
        dc = f"diff_{s}"
        rising_snaps = (mf[mf[dc] > 0].groupby("match_id").first()[["phase"]]
                        .rename(columns={"phase": f"rise_start_phase_{s}"})
                        .reset_index())
        mdf = mdf.merge(rising_snaps, on="match_id", how="left", suffixes=("", "_y"))
        mdf = mdf[[c for c in mdf.columns if not c.endswith("_y")]]
        mdf[f"rise_start_phase_{s}"] = mdf[f"rise_start_phase_{s}"].fillna("unknown")

    P(f"  Enrichment done: {len(mdf)} matches, {len(mdf.columns)} columns")
    return mdf


# ═══════════════════════════════════════════════════════════════
# CLASSIFY RISING / FALLING TYPE
# ═══════════════════════════════════════════════════════════════
def classify_rising_type(row, suffix):
    cp  = row.get(f"change_pct_{suffix}", 0) or 0
    nc  = row.get(f"n_changes_{suffix}", 0) or 0
    ndc = row.get(f"n_direction_changes_{suffix}", 0) or 0
    msm = row.get(f"max_single_move_{suffix}", 0) or 0
    lc  = row.get(f"late_conc_{suffix}", 0.5)
    ns  = row.get("n_snapshots", 0) or 0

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


def classify_falling_type(row, suffix):
    cp  = row.get(f"change_pct_{suffix}", 0) or 0
    nc  = row.get(f"n_changes_{suffix}", 0) or 0
    ndc = row.get(f"n_direction_changes_{suffix}", 0) or 0
    msm = row.get(f"max_single_move_{suffix}", 0) or 0
    lc  = row.get(f"late_conc_{suffix}", 0.5)
    ns  = row.get("n_snapshots", 0) or 0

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
# COMPOSITE SCORING — exact replica of refined_signals.py module5
# ═══════════════════════════════════════════════════════════════
def compute_composite_scores(mdf, non_exotic, league_roi_map):
    """Score every (match, outcome) pair. Returns DataFrame of all scored signals."""
    P("\n  Computing composite scores...")

    all_signals = []
    for _, row in mdf.iterrows():
        mid     = row.get("match_id", "")
        lg      = row.get("league", "")
        country = row.get("country", "")
        md_val  = row.get("match_date")
        status  = row.get("status", "")
        score_val = row.get("score", "")
        actual  = row.get("actual_outcome", "")
        orc     = abs(row.get("overround_change", 0) or 0)

        for suf, out in [("1", "1"), ("x", "X"), ("2", "2")]:
            d  = row.get(f"dir_{suf}", "STABLE")
            cp = row.get(f"change_pct_{suf}", 0) or 0
            co = pd.to_numeric(row.get(f"close_{suf}", np.nan), errors="coerce")
            if pd.isna(co) or co <= 1:
                continue

            # Hit is known only for finished matches
            hit = np.nan
            if status == "finished" and actual:
                hit = 1 if actual == out else 0

            score = 0
            signals = []

            # === RISING signals ===
            if d == "RISING":
                rtype = classify_rising_type(row, suf)

                if rtype == "CORRECTION_UP":
                    score += 30; signals.append("CORRECTION_UP(+30)")
                if rtype == "NEGLECT_UP":
                    score += 20; signals.append("NEGLECT_UP(+20)")
                if rtype == "DRIFT_UP":
                    score += 10; signals.append("DRIFT_UP(+10)")

                nc  = row.get(f"n_changes_{suf}", 0) or 0
                ndc = row.get(f"n_direction_changes_{suf}", 0) or 0
                smoothness = 1 - (ndc / nc) if nc > 0 else 0
                if smoothness > 0.7:
                    score += 10; signals.append("smooth(+10)")

                if rtype == "OVERREACTION_UP":
                    score -= 20; signals.append("OVERREACTION(-20)")
                if rtype == "LATE_SPIKE_UP":
                    score -= 15; signals.append("LATE_SPIKE(-15)")
                if rtype == "BOUNCE_UP":
                    score -= 5; signals.append("BOUNCE(-5)")

            # === FALLING signals ===
            if d == "FALLING":
                ftype = classify_falling_type(row, suf)
                if ftype == "SHARP_DOWN":
                    score += 15; signals.append("SHARP_DOWN(+15)")
                elif ftype == "DRIFT_DOWN":
                    score += 10; signals.append("DRIFT_DOWN(+10)")

            # === Opposite side NEGLECT ===
            opp_map = {"1": ["x", "2"], "x": ["1", "2"], "2": ["1", "x"]}
            for opp_suf in opp_map.get(suf, []):
                opp_d = row.get(f"dir_{opp_suf}", "STABLE")
                if opp_d == "RISING":
                    opp_rtype = classify_rising_type(row, opp_suf)
                    if opp_rtype == "NEGLECT_UP":
                        score += 5; signals.append("opp_NEGLECT(+5)")

            # === Odds filter ===
            if 1.80 <= co <= 4.00:
                score += 10; signals.append("odds_sweet(+10)")
            elif co > 5.0:
                score -= 15; signals.append("odds_high(-15)")
            elif co < 1.30:
                score -= 10; signals.append("odds_vlow(-10)")

            # === League filter ===
            if lg in non_exotic:
                score += 5; signals.append("non_exotic(+5)")
            lg_roi = league_roi_map.get(lg, -1)
            if lg_roi > 20:
                score += 5; signals.append("lg_roi+(+5)")

            # === Overround ===
            if orc < 1.0:
                score += 5; signals.append("orc_stable(+5)")

            all_signals.append({
                "match_id": mid, "outcome": out, "direction": d,
                "close_odds": co, "hit": hit, "score": score,
                "signals": ";".join(signals), "date": md_val,
                "league": lg, "country": country, "status": status,
                "actual_outcome": actual, "match_score": score_val,
                "change_pct": cp,
            })

    sig_df = pd.DataFrame(all_signals)
    P(f"  Total scored outcomes: {len(sig_df):,}")

    # Signal type (primary)
    def _primary_signal(sigs):
        if not sigs: return "NONE"
        for tag in ["CORRECTION_UP", "NEGLECT_UP", "DRIFT_UP",
                     "SHARP_DOWN", "DRIFT_DOWN"]:
            if tag in sigs:
                return tag
        return sigs.split(";")[0].split("(")[0] if sigs else "NONE"

    sig_df["signal_type"] = sig_df["signals"].apply(_primary_signal)
    return sig_df


# ═══════════════════════════════════════════════════════════════
# COMPUTE LEAGUE ROI MAP (from finished matches)
# ═══════════════════════════════════════════════════════════════
def compute_league_roi(mdf):
    """Compute league-level ROI from rising finished matches."""
    fin = mdf[mdf["status"] == "finished"].copy()
    fin = fin[fin["score"].notna() & (fin["score"] != "") & (fin["score"] != "nan")]
    if "actual_outcome" not in fin.columns or fin["actual_outcome"].isna().all():
        fin["actual_outcome"] = fin["score"].apply(_parse_outcome)
    fin = fin[fin["actual_outcome"].notna()]

    league_roi = {}
    for lg, grp in fin.groupby("league"):
        n = len(grp)
        if n < 10:
            continue
        # Compute simplified league ROI based on rising outcomes
        wins = 0; total = 0
        for suffix, out in [("1", "1"), ("x", "X"), ("2", "2")]:
            rising = grp[grp.get(f"dir_{suffix}", pd.Series("STABLE")) == "RISING"]
            if len(rising) == 0:
                continue
            h = (rising["actual_outcome"] == out).sum()
            wins += h; total += len(rising)
        if total > 0:
            acc = wins / total
            avg_odds = 3.0  # approximate
            roi = (acc * avg_odds - 1) * 100
            league_roi[lg] = roi

    return league_roi


# ═══════════════════════════════════════════════════════════════
# SECTION 1: INIT — Full data load, enrich, score, cache
# ═══════════════════════════════════════════════════════════════
def cmd_init():
    """Full data load, enrichment, scoring, and cache save."""
    P("=" * 70)
    P("  INIT — Full data load & cache build")
    P("=" * 70)
    t0 = time.time()

    # 1. Load match_analysis_final.csv
    P("\n[1/5] Loading match-level data...")
    match_df = load_match_df()

    # Parse actual outcome for finished matches
    fin_mask = match_df["status"] == "finished"
    if "actual_outcome" not in match_df.columns:
        match_df["actual_outcome"] = None
    mask_need = fin_mask & (match_df["actual_outcome"].isna() |
                            (match_df["actual_outcome"] == ""))
    match_df.loc[mask_need, "actual_outcome"] = (
        match_df.loc[mask_need, "score"].apply(_parse_outcome))

    # 2. Load raw cycles
    P("\n[2/5] Loading raw cycle data...")
    master = load_master()

    # 3. Enrich ALL matches
    P("\n[3/5] Enriching matches with snapshot data...")
    enriched = enrich_matches(match_df, master)
    del master; gc.collect()

    # 4. Compute parameters
    P("\n[4/5] Computing scoring parameters...")
    lg_counts = enriched["league"].value_counts()
    non_exotic = set(lg_counts[lg_counts >= 30].index)
    league_roi_map = compute_league_roi(enriched)

    P(f"  Non-exotic leagues: {len(non_exotic)}")
    P(f"  Leagues with ROI>20: "
      f"{sum(1 for v in league_roi_map.values() if v > 20)}")

    # 5. Compute composite scores
    P("\n[5/5] Scoring all (match, outcome) pairs...")
    sig_df = compute_composite_scores(enriched, non_exotic, league_roi_map)

    # Dedup: keep highest-scoring outcome per match
    sig_df_dedup = (sig_df.sort_values("score", ascending=False)
                    .drop_duplicates(subset=["match_id"], keep="first"))

    # Stats
    n_total  = len(sig_df_dedup)
    n_fin    = (sig_df_dedup["status"] == "finished").sum()
    n_up     = (sig_df_dedup["status"] != "finished").sum()
    n_50     = (sig_df_dedup["score"] >= SCORE_THRESHOLD_A).sum()
    n_55     = (sig_df_dedup["score"] >= SCORE_THRESHOLD_B).sum()
    n_50_up  = ((sig_df_dedup["score"] >= SCORE_THRESHOLD_A) &
                (sig_df_dedup["status"] != "finished")).sum()

    P(f"\n  Score distribution:")
    P(sig_df["score"].describe().to_string())
    P(f"\n  Matches total: {n_total}")
    P(f"  Finished:      {n_fin}")
    P(f"  Upcoming:      {n_up}")
    P(f"  Score >= 50:   {n_50} (upcoming: {n_50_up})")
    P(f"  Score >= 55:   {n_55}")

    # Backtest summary for finished matches with score >= 50
    fin_50 = sig_df_dedup[
        (sig_df_dedup["status"] == "finished") &
        (sig_df_dedup["score"] >= SCORE_THRESHOLD_A) &
        (sig_df_dedup["hit"].notna())
    ]
    if len(fin_50) > 0:
        acc = fin_50["hit"].mean()
        ao  = fin_50["close_odds"].mean()
        roi = (acc * ao - 1) * 100
        pv  = binom_pval(fin_50["hit"].sum(), len(fin_50))
        P(f"\n  Backtest (finished, score>=50, deduped):")
        P(f"    N={len(fin_50)}, Acc={acc*100:.1f}%, "
          f"AvgOdds={ao:.2f}, ROI={roi:+.1f}%, p={pv:.6f}")

    # Save cache
    cache_data = {
        "sig_df": sig_df,
        "sig_df_dedup": sig_df_dedup,
        "non_exotic": non_exotic,
        "league_roi_map": league_roi_map,
        "enriched_cols": list(enriched.columns),
        "timestamp": datetime.now().isoformat(),
    }
    cache_path = os.path.join(CACHE_DIR, "scored_cache.pkl")
    with open(cache_path, "wb") as f:
        pickle.dump(cache_data, f, protocol=4)
    P(f"\n  Cache saved: {cache_path}")
    P(f"    Size: {os.path.getsize(cache_path) / 1e6:.1f} MB")

    # Also save params as JSON for inspection
    params_path = os.path.join(CACHE_DIR, "params.json")
    with open(params_path, "w") as f:
        json.dump({
            "non_exotic": sorted(non_exotic),
            "league_roi_map": {k: round(v, 2) for k, v in league_roi_map.items()},
            "n_matches": n_total,
            "n_finished": int(n_fin),
            "n_upcoming": int(n_up),
            "timestamp": datetime.now().isoformat(),
        }, f, indent=2, ensure_ascii=False)

    elapsed = time.time() - t0
    P(f"\n  INIT complete in {elapsed/60:.1f} minutes")
    P(f"  Run  python trader.py --scan  to see current alerts")


def load_cache():
    """Load cached scored data. Returns (sig_df, sig_df_dedup, params) or exits."""
    cache_path = os.path.join(CACHE_DIR, "scored_cache.pkl")
    if not os.path.exists(cache_path):
        P("  ERROR: No cache found. Run  python trader.py --init  first.")
        sys.exit(1)
    with open(cache_path, "rb") as f:
        data = pickle.load(f)
    ts = data.get("timestamp", "unknown")
    P(f"  Cache loaded (built: {ts})")
    return data


# ═══════════════════════════════════════════════════════════════
# SECTION 2: SCAN — Show current alerts
# ═══════════════════════════════════════════════════════════════
def cmd_scan(args):
    """Show current high-score alerts for upcoming matches."""
    P("=" * 70)
    P("  SCANNER — Composite Score Alerts")
    P("=" * 70)

    cache = load_cache()
    sig_df = cache["sig_df"]

    # Filter for upcoming (not finished) matches with score >= threshold
    # Use NON-deduped sig_df so we can show all high-scoring outcomes
    upcoming = sig_df[sig_df["status"] != "finished"].copy()
    alerts_a = upcoming[upcoming["score"] >= SCORE_THRESHOLD_A].copy()

    # Dedup per match: keep highest-scoring outcome per match_id
    alerts_a = (alerts_a.sort_values("score", ascending=False)
                .drop_duplicates(subset=["match_id"], keep="first"))

    # Further dedup: same team pair may appear with different dates
    # (data artefact from missing match_date in early cycles)
    alerts_a["_home"] = alerts_a["match_id"].str.split("|").str[2]
    alerts_a["_away"] = alerts_a["match_id"].str.split("|").str[3]
    alerts_a["_teams"] = alerts_a["_home"] + "|" + alerts_a["_away"]
    alerts_a = (alerts_a.sort_values("score", ascending=False)
                .drop_duplicates(subset=["_teams"], keep="first"))
    alerts_a = alerts_a.drop(columns=["_home", "_away", "_teams"])
    alerts_a = alerts_a.sort_values("score", ascending=False).reset_index(drop=True)

    n_alerts = len(alerts_a)
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    P(f"\n  Scan time: {now_str}")
    P(f"  Upcoming matches: {len(upcoming['match_id'].unique())}")
    P(f"  Alerts (score >= {SCORE_THRESHOLD_A}): {n_alerts}")

    if n_alerts == 0:
        P("\n  No signals above threshold. Wait for new data or re-run --init.")
        return

    P(f"\n  {'#':>3}  {'Score':>5}  {'Match':45s}  {'Out':>3}  "
      f"{'Odds':>6}  {'Type':18s}  {'Signals'}")
    P("  " + "-" * 140)

    for i, (_, a) in enumerate(alerts_a.iterrows(), 1):
        info = parse_match_id(a["match_id"])
        match_str = f"{info['home']} vs {info['away']}"
        if len(match_str) > 42:
            match_str = match_str[:42] + "..."
        date_str = info["date"]
        ko_str = info["kick_off"]
        P(f"  {i:>3}  [{a['score']:>3}]  "
          f"{date_str} {ko_str}  {match_str:45s}  "
          f"{a['outcome']:>3}  {a['close_odds']:6.2f}  "
          f"{a['signal_type']:18s}  {a['signals'][:55]}")

        if i >= 50:
            P(f"  ... ({n_alerts - 50} more)")
            break

    # Summary stats
    P(f"\n  --- Alert Summary ---")
    P(f"  Score >= {SCORE_THRESHOLD_A}: {n_alerts} matches")
    alerts_b = alerts_a[alerts_a["score"] >= SCORE_THRESHOLD_B]
    P(f"  Score >= {SCORE_THRESHOLD_B}: {len(alerts_b)} matches (Account B)")
    P(f"  Avg score: {alerts_a['score'].mean():.1f}")
    P(f"  Avg odds:  {alerts_a['close_odds'].mean():.2f}")
    P(f"  Signal type breakdown:")
    for st, cnt in alerts_a["signal_type"].value_counts().items():
        P(f"    {st:20s}: {cnt}")

    # CORRECTION_UP monitoring
    n_corr = (alerts_a["signal_type"] == "CORRECTION_UP").sum()
    P(f"\n  CORRECTION_UP alerts: {n_corr}")
    if n_corr == 0:
        P("  !! WARNING: No CORRECTION_UP signals detected. "
          "This was the strongest signal (75% acc). Monitor closely.")

    # Kelly sizing info
    acc_hist = 0.458  # from backtest
    avg_odds_hist = 2.77  # approximate from backtest
    hk = kelly_fraction(acc_hist, avg_odds_hist)
    P(f"\n  Kelly (Half-Kelly based on backtest): {hk*100:.2f}% of bankroll")
    P(f"  Suggested stake per bet: {BANKROLL_START * hk:.0f} EUR "
      f"(on {BANKROLL_START:.0f} EUR bankroll)")

    # Save alerts to CSV
    ts_file = datetime.now().strftime("%Y-%m-%d_%H%M")
    alert_path = os.path.join(ALERTS_DIR, f"{ts_file}_alerts.csv")
    alerts_a.to_csv(alert_path, index=False, sep=";")
    P(f"\n  Alerts saved: {alert_path}")

    # Auto-add to trades if --add flag
    if args.add:
        _add_alerts_to_trades(alerts_a)

    return alerts_a


def _add_alerts_to_trades(alerts_df):
    """Add scanned alerts to trades.csv for both accounts."""
    P(f"\n  --- Adding alerts to trades ---")

    trades = _load_trades()
    existing_ids = set(trades["match_id"].tolist()) if len(trades) > 0 else set()

    new_trades = []
    next_id = (trades["trade_id"].max() + 1) if len(trades) > 0 else 1

    for _, alert in alerts_df.iterrows():
        mid = alert["match_id"]

        # Check if this match already in trades (any account)
        if mid in existing_ids:
            continue

        info = parse_match_id(mid)
        now = datetime.now()

        # Account A: score >= 50
        new_trades.append({
            "trade_id": int(next_id),
            "date": now.strftime("%Y-%m-%d"),
            "time": now.strftime("%H:%M"),
            "match_id": mid,
            "home": info["home"],
            "away": info["away"],
            "league": alert.get("league", ""),
            "country": alert.get("country", ""),
            "predicted_outcome": alert["outcome"],
            "score_composite": int(alert["score"]),
            "signal_type": alert.get("signal_type", ""),
            "odds_at_signal": round(alert["close_odds"], 2),
            "stake_pct": STAKE_PCT * 100,
            "stake_eur": round(BANKROLL_START * STAKE_PCT, 2),
            "account": "A",
            "status": "pending",
            "actual_outcome": "",
            "actual_score": "",
            "profit_loss": 0.0,
            "cumulative_pnl": 0.0,
            "notes": alert.get("signals", ""),
        })
        next_id += 1

        # Account B: score >= 55
        if alert["score"] >= SCORE_THRESHOLD_B:
            new_trades.append({
                "trade_id": int(next_id),
                "date": now.strftime("%Y-%m-%d"),
                "time": now.strftime("%H:%M"),
                "match_id": mid,
                "home": info["home"],
                "away": info["away"],
                "league": alert.get("league", ""),
                "country": alert.get("country", ""),
                "predicted_outcome": alert["outcome"],
                "score_composite": int(alert["score"]),
                "signal_type": alert.get("signal_type", ""),
                "odds_at_signal": round(alert["close_odds"], 2),
                "stake_pct": STAKE_PCT * 100,
                "stake_eur": round(BANKROLL_START * STAKE_PCT, 2),
                "account": "B",
                "status": "pending",
                "actual_outcome": "",
                "actual_score": "",
                "profit_loss": 0.0,
                "cumulative_pnl": 0.0,
                "notes": alert.get("signals", ""),
            })
            next_id += 1

    if not new_trades:
        P("  No new trades to add (all already tracked).")
        return

    new_df = pd.DataFrame(new_trades, columns=TRADES_COLUMNS)
    trades = pd.concat([trades, new_df], ignore_index=True)

    # Recalculate cumulative PnL per account
    for acc in ("A", "B"):
        mask = trades["account"] == acc
        cum = trades.loc[mask, "profit_loss"].cumsum()
        trades.loc[mask, "cumulative_pnl"] = cum

    _save_trades(trades)
    n_a = sum(1 for t in new_trades if t["account"] == "A")
    n_b = sum(1 for t in new_trades if t["account"] == "B")
    P(f"  Added {n_a} trades to Account A, {n_b} to Account B")
    P(f"  Total trades in file: {len(trades)}")


# ═══════════════════════════════════════════════════════════════
# SECTION 3: TRADE MANAGEMENT
# ═══════════════════════════════════════════════════════════════
def _load_trades():
    """Load trades.csv or return empty DataFrame."""
    if os.path.exists(TRADES_FILE):
        try:
            df = pd.read_csv(TRADES_FILE, sep=";")
            return df
        except Exception as e:
            P(f"  Warning: Could not load trades.csv: {e}")
    return pd.DataFrame(columns=TRADES_COLUMNS)


def _save_trades(df):
    """Save trades.csv with backup."""
    if os.path.exists(TRADES_FILE):
        backup = TRADES_FILE.replace(".csv",
            f"_backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
        shutil.copy2(TRADES_FILE, backup)
    df.to_csv(TRADES_FILE, index=False, sep=";")
    P(f"  Saved: {TRADES_FILE}")


def cmd_update():
    """Update finished matches in trades.csv with actual results."""
    P("=" * 70)
    P("  UPDATE — Check finished matches & compute P/L")
    P("=" * 70)

    trades = _load_trades()
    if len(trades) == 0:
        P("\n  No trades found. Run --scan --add first.")
        return

    pending = trades[trades["status"] == "pending"]
    P(f"\n  Total trades: {len(trades)}")
    P(f"  Pending: {len(pending)}")

    if len(pending) == 0:
        P("  No pending trades to update.")
        return

    # Load cache to get latest match data
    cache = load_cache()
    sig_df = cache["sig_df"]

    # Build lookup from sig_df: match_id -> (status, actual_outcome, match_score)
    # Use one row per match_id (they all share the same match status/score)
    match_info = (sig_df.drop_duplicates(subset=["match_id"])
                  .set_index("match_id")[["status", "actual_outcome", "match_score"]])

    updated = 0
    for idx, trade in pending.iterrows():
        mid = trade["match_id"]
        if mid not in match_info.index:
            continue

        m = match_info.loc[mid]
        if m["status"] != "finished":
            continue

        actual = m.get("actual_outcome", "")
        if not actual or pd.isna(actual):
            continue

        predicted = trade["predicted_outcome"]
        odds = trade["odds_at_signal"]
        stake = trade["stake_eur"]

        hit = (actual == predicted)
        pl = stake * (odds - 1) if hit else -stake

        trades.at[idx, "actual_outcome"] = actual
        trades.at[idx, "actual_score"] = m.get("match_score", "")
        trades.at[idx, "status"] = "won" if hit else "lost"
        trades.at[idx, "profit_loss"] = round(pl, 2)
        updated += 1

    if updated == 0:
        P("\n  No matches have finished since last update.")
        P("  Tip: Run --init to refresh data from new cycle files.")
        return

    # Recalculate cumulative PnL per account
    for acc in ("A", "B"):
        mask = trades["account"] == acc
        resolved = mask & trades["status"].isin(["won", "lost"])
        cum = trades.loc[mask, "profit_loss"].cumsum()
        trades.loc[mask, "cumulative_pnl"] = cum

    _save_trades(trades)

    P(f"\n  Updated {updated} trades.")

    # Show updated results
    for acc in ("A", "B"):
        acc_trades = trades[trades["account"] == acc]
        resolved = acc_trades[acc_trades["status"].isin(["won", "lost"])]
        if len(resolved) == 0:
            continue
        wins = (resolved["status"] == "won").sum()
        n = len(resolved)
        total_pl = resolved["profit_loss"].sum()
        P(f"\n  Account {acc}: {wins}/{n} won "
          f"({wins/n*100:.1f}%), P/L: {total_pl:+.2f} EUR")


# ═══════════════════════════════════════════════════════════════
# SECTION 4: DAILY REPORT
# ═══════════════════════════════════════════════════════════════
def cmd_report(args):
    """Daily dashboard or weekly validation report."""
    if args.weekly:
        cmd_report_weekly()
        return

    P("=" * 70)
    P("  DAILY DASHBOARD")
    P("=" * 70)

    trades = _load_trades()
    now = datetime.now()
    today = now.strftime("%Y-%m-%d")
    yesterday = (now - timedelta(days=1)).strftime("%Y-%m-%d")

    P(f"\n  Date: {today}")
    P(f"  Time: {now.strftime('%H:%M')}")

    if len(trades) == 0:
        P("\n  No trades recorded yet. Run --scan --add first.")
        _show_current_signals()
        return

    resolved = trades[trades["status"].isin(["won", "lost"])].copy()
    pending = trades[trades["status"] == "pending"]

    # ── Yesterday's Results ──
    P(f"\n  --- Yesterday's Results ({yesterday}) ---")
    yest_trades = resolved[resolved["date"] == yesterday]
    if len(yest_trades) > 0:
        for acc in ("A", "B"):
            at = yest_trades[yest_trades["account"] == acc]
            if len(at) == 0: continue
            wins = (at["status"] == "won").sum()
            pl = at["profit_loss"].sum()
            P(f"  Account {acc}: {wins}/{len(at)} won, P/L: {pl:+.2f} EUR")
            for _, t in at.iterrows():
                result_str = "WIN" if t["status"] == "won" else "LOSS"
                P(f"    {result_str} | {t['home']} vs {t['away']} | "
                  f"{t['predicted_outcome']} @ {t['odds_at_signal']:.2f} | "
                  f"Score: {t['actual_score']} | P/L: {t['profit_loss']:+.2f}")
    else:
        P("  No finished trades from yesterday.")

    # ── Overall Stats ──
    P(f"\n  --- Overall Stats ---")
    for acc in ("A", "B"):
        acc_resolved = resolved[resolved["account"] == acc]
        acc_pending = pending[pending["account"] == acc]

        if len(acc_resolved) == 0:
            P(f"  Account {acc}: {len(acc_pending)} pending, 0 resolved")
            continue

        n = len(acc_resolved)
        wins = (acc_resolved["status"] == "won").sum()
        acc_pct = wins / n * 100
        total_pl = acc_resolved["profit_loss"].sum()
        avg_odds = acc_resolved["odds_at_signal"].mean()
        roi = total_pl / (n * FLAT_STAKE) * 100

        # Equity
        eq_data = acc_resolved.sort_values("date")
        eq_bets = pd.DataFrame({
            "odds": eq_data["odds_at_signal"].values,
            "hit": (eq_data["status"] == "won").astype(int).values
        })
        eq = equity_curve(eq_bets, BANKROLL_START, STAKE_PCT)
        md = max_drawdown(eq)
        ll = longest_losing((acc_resolved["status"] == "won").astype(int).values)

        hk = kelly_fraction(wins/n, avg_odds)
        lo, hi = wilson_ci(wins, n)

        P(f"\n  Account {acc} (threshold >= "
          f"{SCORE_THRESHOLD_A if acc == 'A' else SCORE_THRESHOLD_B}):")
        P(f"    Resolved: {n} | Pending: {len(acc_pending)}")
        P(f"    Wins: {wins}/{n} ({acc_pct:.1f}%) "
          f"[95% CI: {lo*100:.1f}-{hi*100:.1f}%]")
        P(f"    Avg Odds: {avg_odds:.2f}")
        P(f"    ROI: {roi:+.1f}%")
        P(f"    Total P/L: {total_pl:+.2f} EUR")
        P(f"    Max Drawdown: {md:.1f}%")
        P(f"    Longest losing streak: {ll}")
        P(f"    Bankroll: {eq[-1]:,.0f} EUR")
        P(f"    Half-Kelly: {hk*100:.2f}%")

    # ── Rolling 50-bet stats ──
    P(f"\n  --- Rolling 50-bet Stats ---")
    for acc in ("A", "B"):
        acc_resolved = resolved[resolved["account"] == acc].sort_values("date")
        if len(acc_resolved) < 10:
            continue
        last_50 = acc_resolved.tail(50)
        w50 = (last_50["status"] == "won").sum()
        n50 = len(last_50)
        pl50 = last_50["profit_loss"].sum()
        P(f"  Account {acc} (last {n50}): "
          f"{w50}/{n50} ({w50/n50*100:.1f}%), P/L: {pl50:+.2f} EUR")

    # ── Stop-Loss Rules Check ──
    _check_stop_rules(trades)

    # ── Today's Signals ──
    _show_current_signals()


def _show_current_signals():
    """Show top signals from cache for today."""
    P(f"\n  --- Current Signals ---")
    try:
        cache = load_cache()
    except SystemExit:
        P("  No cache available. Run --init first.")
        return

    sig_df = cache["sig_df"]
    upcoming = sig_df[sig_df["status"] != "finished"]
    alerts = upcoming[upcoming["score"] >= SCORE_THRESHOLD_A].copy()
    alerts = (alerts.sort_values("score", ascending=False)
              .drop_duplicates(subset=["match_id"], keep="first"))

    # Dedup by team pair
    alerts["_home"] = alerts["match_id"].str.split("|").str[2]
    alerts["_away"] = alerts["match_id"].str.split("|").str[3]
    alerts["_teams"] = alerts["_home"] + "|" + alerts["_away"]
    alerts = (alerts.sort_values("score", ascending=False)
              .drop_duplicates(subset=["_teams"], keep="first"))
    alerts = alerts.drop(columns=["_home", "_away", "_teams"]).head(15)

    if len(alerts) == 0:
        P("  No current signals above threshold.")
        return

    P(f"  Top {len(alerts)} alerts (score >= {SCORE_THRESHOLD_A}):")
    for i, (_, a) in enumerate(alerts.iterrows(), 1):
        info = parse_match_id(a["match_id"])
        P(f"  {i:>2}. [{a['score']:>3}] {info['date']} {info['kick_off']} "
          f"{info['home']} vs {info['away']} | "
          f"{a['outcome']} @ {a['close_odds']:.2f} | {a['signal_type']}")


# ═══════════════════════════════════════════════════════════════
# SECTION 5: MONITORING & STOP-LOSS
# ═══════════════════════════════════════════════════════════════
def _check_stop_rules(trades):
    """Check all stop-loss rules and display alerts."""
    P(f"\n  --- Stop-Loss Rules Check ---")

    for acc in ("A", "B"):
        resolved = trades[(trades["account"] == acc) &
                         trades["status"].isin(["won", "lost"])].copy()
        resolved = resolved.sort_values("date")
        n = len(resolved)

        if n < STOP_RULES["min_bets_for_eval"]:
            P(f"  Account {acc}: {n}/{STOP_RULES['min_bets_for_eval']} "
              f"bets needed for rule evaluation")
            continue

        P(f"\n  Account {acc}:")
        alerts = []

        # 1. Max drawdown
        eq_bets = pd.DataFrame({
            "odds": resolved["odds_at_signal"].values,
            "hit": (resolved["status"] == "won").astype(int).values
        })
        eq = equity_curve(eq_bets, BANKROLL_START, STAKE_PCT)
        md = max_drawdown(eq)
        if md > STOP_RULES["max_drawdown_pct"]:
            alerts.append(f"  !! STOP: Max drawdown {md:.1f}% > "
                         f"{STOP_RULES['max_drawdown_pct']}%")
        elif md > STOP_RULES["pause_drawdown_pct"]:
            alerts.append(f"  !! PAUSE: Drawdown {md:.1f}% > "
                         f"{STOP_RULES['pause_drawdown_pct']}%")
        else:
            P(f"    Drawdown: {md:.1f}% - OK")

        # 2. Accuracy over last 50 bets
        last_50 = resolved.tail(50)
        w50 = (last_50["status"] == "won").sum()
        acc_50 = w50 / len(last_50) * 100
        if acc_50 < STOP_RULES["min_accuracy_50bets"]:
            alerts.append(f"  !! STOP: Last-50 accuracy {acc_50:.1f}% < "
                         f"{STOP_RULES['min_accuracy_50bets']}%")
        else:
            P(f"    Last-50 accuracy: {acc_50:.1f}% - OK")

        # 3. Consecutive losses
        results = (resolved["status"] == "won").astype(int).values
        ll = longest_losing(results)
        # Also check current streak at end
        current_streak = 0
        for r in reversed(results):
            if r == 0: current_streak += 1
            else: break
        if current_streak >= STOP_RULES["max_consecutive_losses"]:
            alerts.append(f"  !! PAUSE: {current_streak} consecutive losses "
                         f"(limit: {STOP_RULES['max_consecutive_losses']})")
        else:
            P(f"    Current loss streak: {current_streak} "
              f"(max historical: {ll}) - OK")

        # 4. Negative weeks
        resolved_c = resolved.copy()
        resolved_c["week"] = pd.to_datetime(resolved_c["date"]).dt.isocalendar().week
        resolved_c["year"] = pd.to_datetime(resolved_c["date"]).dt.year
        weekly_pl = resolved_c.groupby(["year", "week"])["profit_loss"].sum()
        neg_weeks_streak = 0
        for pl in reversed(weekly_pl.values):
            if pl < 0: neg_weeks_streak += 1
            else: break
        if neg_weeks_streak >= STOP_RULES["negative_weeks"]:
            alerts.append(f"  !! PAUSE: {neg_weeks_streak} consecutive "
                         f"negative weeks (limit: {STOP_RULES['negative_weeks']})")
        else:
            P(f"    Negative weeks streak: {neg_weeks_streak} - OK")

        # Show alerts
        if alerts:
            for a in alerts:
                P(a)
        else:
            P(f"    All rules passed - CLEAR")


# ═══════════════════════════════════════════════════════════════
# SECTION 6: WEEKLY VALIDATION REPORT
# ═══════════════════════════════════════════════════════════════
def cmd_report_weekly():
    """Weekly validation report with statistical tests."""
    P("=" * 70)
    P("  WEEKLY VALIDATION REPORT")
    P("=" * 70)

    trades = _load_trades()
    now = datetime.now()

    if len(trades) == 0:
        P("\n  No trades recorded yet.")
        return

    resolved = trades[trades["status"].isin(["won", "lost"])].copy()
    if len(resolved) == 0:
        P("\n  No resolved trades yet.")
        return

    resolved["date_dt"] = pd.to_datetime(resolved["date"])

    # ── 1. Binomial Test vs Expected ──
    P(f"\n  --- 1. Statistical Validation ---")
    expected_acc = 0.458  # from backtest

    for acc in ("A", "B"):
        acc_res = resolved[resolved["account"] == acc]
        if len(acc_res) == 0:
            continue

        n = len(acc_res)
        wins = (acc_res["status"] == "won").sum()
        obs_acc = wins / n

        # Test vs random (1/3)
        pv_random = binom_pval(wins, n, NULL_P)
        # Test vs expected (0.458)
        pv_expect = sp_stats.binomtest(
            int(wins), int(n), expected_acc).pvalue
        lo, hi = wilson_ci(wins, n)

        P(f"\n  Account {acc}: {wins}/{n} = {obs_acc*100:.1f}%")
        P(f"    Expected (backtest): {expected_acc*100:.1f}%")
        P(f"    95% CI: [{lo*100:.1f}%, {hi*100:.1f}%]")
        P(f"    p-value vs random (33.3%): {pv_random:.4f} "
          f"{'** SIGNIFICANT' if pv_random < 0.05 else '- not sig'}")
        P(f"    p-value vs expected (45.8%): {pv_expect:.4f}")

        if obs_acc < expected_acc * 0.8:
            P(f"    !! WARNING: Accuracy {obs_acc*100:.1f}% is >20% below "
              f"expected {expected_acc*100:.1f}% — possible strategy decay")
        elif obs_acc > expected_acc * 1.2:
            P(f"    >> ABOVE EXPECTED: Running hot at {obs_acc*100:.1f}%")

    # ── 2. Feature Drift Analysis ──
    P(f"\n  --- 2. Feature Drift Analysis ---")
    for acc in ("A", "B"):
        acc_res = resolved[resolved["account"] == acc].sort_values("date")
        if len(acc_res) < 20:
            P(f"  Account {acc}: Too few trades ({len(acc_res)}) for drift analysis")
            continue

        # Avg score over time
        acc_res = acc_res.copy()
        acc_res["score_roll"] = acc_res["score_composite"].rolling(
            10, min_periods=5).mean()
        acc_res["odds_roll"] = acc_res["odds_at_signal"].rolling(
            10, min_periods=5).mean()
        acc_res["acc_roll"] = (acc_res["status"] == "won").astype(int).rolling(
            20, min_periods=10).mean()

        latest = acc_res.tail(10)
        oldest = acc_res.head(10)

        P(f"\n  Account {acc}:")
        P(f"    Avg composite score - first 10: {oldest['score_composite'].mean():.1f} "
          f"| last 10: {latest['score_composite'].mean():.1f}")
        P(f"    Avg odds - first 10: {oldest['odds_at_signal'].mean():.2f} "
          f"| last 10: {latest['odds_at_signal'].mean():.2f}")

        # Check if score is drifting down
        if len(acc_res) >= 20:
            first_half = acc_res.head(len(acc_res)//2)["score_composite"]
            second_half = acc_res.tail(len(acc_res)//2)["score_composite"]
            t_stat, t_pval = sp_stats.ttest_ind(first_half, second_half)
            P(f"    Score drift t-test: t={t_stat:.2f}, p={t_pval:.4f}")
            if t_pval < 0.05 and second_half.mean() < first_half.mean():
                P(f"    !! WARNING: Composite scores dropping significantly")

    # ── 3. Signal Quality ──
    P(f"\n  --- 3. Signal Quality by Type ---")
    for acc in ("A", "B"):
        acc_res = resolved[resolved["account"] == acc]
        if len(acc_res) == 0: continue
        P(f"\n  Account {acc}:")
        st_group = acc_res.groupby("signal_type").agg(
            N=("status", "count"),
            Wins=("status", lambda x: (x == "won").sum()),
            AvgScore=("score_composite", "mean"),
            AvgOdds=("odds_at_signal", "mean"),
        )
        st_group["Acc%"] = (st_group["Wins"] / st_group["N"] * 100).round(1)
        st_group["ROI%"] = ((st_group["Acc%"]/100 * st_group["AvgOdds"] - 1) * 100).round(1)
        st_group = st_group.sort_values("N", ascending=False)
        P(st_group.to_string())

    # ── 4. CORRECTION_UP Monitoring ──
    P(f"\n  --- 4. CORRECTION_UP Monitoring ---")
    corr_trades = resolved[resolved["signal_type"] == "CORRECTION_UP"]
    n_corr = len(corr_trades)
    P(f"  CORRECTION_UP trades: {n_corr}")
    if n_corr > 0:
        wins_corr = (corr_trades["status"] == "won").sum()
        P(f"  Wins: {wins_corr}/{n_corr} ({wins_corr/n_corr*100:.1f}%)")
        P(f"  Expected (backtest): 75.0% (N=28)")
    else:
        P("  !! No CORRECTION_UP trades recorded.")
        P("  This was the strongest signal. Check if detection is still working.")

    # Check frequency from cache
    try:
        cache = load_cache()
        sig_df = cache["sig_df"]
        fin_sig = sig_df[sig_df["status"] == "finished"]
        corr_in_data = fin_sig[fin_sig["signal_type"] == "CORRECTION_UP"]
        P(f"  CORRECTION_UP in full dataset: {len(corr_in_data)} occurrences")
        P(f"  CORRECTION_UP % of scored: {len(corr_in_data)/len(fin_sig)*100:.2f}%")
    except Exception:
        pass

    # ── 5. A/B Comparison ──
    P(f"\n  --- 5. A/B Comparison ---")
    for acc in ("A", "B"):
        acc_res = resolved[resolved["account"] == acc]
        label = f">={SCORE_THRESHOLD_A}" if acc == "A" else f">={SCORE_THRESHOLD_B}"
        if len(acc_res) == 0:
            P(f"  Account {acc} ({label}): No data yet")
            continue

        n = len(acc_res); wins = (acc_res["status"] == "won").sum()
        pl = acc_res["profit_loss"].sum()
        avg_odds = acc_res["odds_at_signal"].mean()
        P(f"  Account {acc} ({label}): "
          f"{wins}/{n} ({wins/n*100:.1f}%), "
          f"P/L: {pl:+.2f} EUR, Avg Odds: {avg_odds:.2f}")

    # A/B significance test
    a_res = resolved[resolved["account"] == "A"]
    b_res = resolved[resolved["account"] == "B"]
    if len(a_res) >= 20 and len(b_res) >= 20:
        a_wins = (a_res["status"] == "won").sum()
        b_wins = (b_res["status"] == "won").sum()
        # Fisher exact test
        from scipy.stats import fisher_exact
        table = [[a_wins, len(a_res) - a_wins],
                 [b_wins, len(b_res) - b_wins]]
        odds_r, fep = fisher_exact(table)
        P(f"\n  A vs B Fisher exact test: p={fep:.4f}, OR={odds_r:.2f}")
        if fep < 0.05:
            P("  >> Significant difference between accounts!")
        else:
            P("  No significant difference yet.")
    else:
        total_needed = 200
        have = min(len(a_res), len(b_res))
        P(f"\n  Need {total_needed} bets per account for robust comparison. "
          f"Currently: A={len(a_res)}, B={len(b_res)}")

    # ── 6. Weekly P/L Breakdown ──
    P(f"\n  --- 6. Weekly P/L Breakdown ---")
    for acc in ("A", "B"):
        acc_res = resolved[resolved["account"] == acc].copy()
        if len(acc_res) == 0: continue
        acc_res["week"] = acc_res["date_dt"].dt.isocalendar().week.astype(int)
        acc_res["year"] = acc_res["date_dt"].dt.year

        P(f"\n  Account {acc}:")
        weekly = acc_res.groupby(["year", "week"]).agg(
            N=("status", "count"),
            Wins=("status", lambda x: (x == "won").sum()),
            PL=("profit_loss", "sum"),
        ).reset_index()
        weekly["Acc%"] = (weekly["Wins"] / weekly["N"] * 100).round(1)
        for _, w in weekly.iterrows():
            P(f"    Week {int(w['year'])}-W{int(w['week']):02d}: "
              f"{int(w['Wins'])}/{int(w['N'])} ({w['Acc%']:.1f}%), "
              f"P/L: {w['PL']:+.2f} EUR")

    # ── 7. Equity Curve Plot ──
    _plot_equity(resolved)

    # Save weekly report
    report_path = os.path.join(LOGS_DIR,
        f"weekly_report_{now.strftime('%Y%m%d')}.txt")
    P(f"\n  Weekly report complete.")


def _plot_equity(resolved):
    """Generate equity curve plot for both accounts."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    for i, acc in enumerate(("A", "B")):
        ax = axes[i]
        acc_res = resolved[resolved["account"] == acc].sort_values("date")
        if len(acc_res) < 2:
            ax.text(0.5, 0.5, f"Account {acc}\nNot enough data",
                    ha="center", va="center", transform=ax.transAxes)
            continue

        eq_bets = pd.DataFrame({
            "odds": acc_res["odds_at_signal"].values,
            "hit": (acc_res["status"] == "won").astype(int).values
        })
        eq = equity_curve(eq_bets, BANKROLL_START, STAKE_PCT)
        ax.plot(eq, linewidth=1.5, color="steelblue")
        ax.axhline(BANKROLL_START, ls="--", color="grey", alpha=0.5)
        ax.fill_between(range(len(eq)), BANKROLL_START, eq,
                        where=eq >= BANKROLL_START, alpha=0.2, color="green")
        ax.fill_between(range(len(eq)), BANKROLL_START, eq,
                        where=eq < BANKROLL_START, alpha=0.2, color="red")
        ax.set_xlabel("Bet #")
        ax.set_ylabel("Bankroll (EUR)")
        thr = SCORE_THRESHOLD_A if acc == "A" else SCORE_THRESHOLD_B
        n = len(acc_res)
        wins = (acc_res["status"] == "won").sum()
        ax.set_title(f"Account {acc} (>={thr}) | "
                     f"{wins}/{n} ({wins/n*100:.1f}%) | "
                     f"Final: {eq[-1]:,.0f} EUR")

    plt.tight_layout()
    plot_path = os.path.join(PLOTS_DIR, "equity_curve.png")
    plt.savefig(plot_path, dpi=150)
    plt.close()
    P(f"\n  Equity curve saved: {plot_path}")


# ═══════════════════════════════════════════════════════════════
# SECTION 7: WATCH MODE
# ═══════════════════════════════════════════════════════════════
def cmd_watch(args):
    """Auto-refresh scanner every N seconds."""
    P(f"  Watch mode: refreshing every {SCAN_INTERVAL_SEC} seconds")
    P(f"  Press Ctrl+C to stop\n")
    try:
        while True:
            cmd_scan(args)
            P(f"\n  Next scan in {SCAN_INTERVAL_SEC} seconds...")
            time.sleep(SCAN_INTERVAL_SEC)
    except KeyboardInterrupt:
        P("\n  Watch mode stopped.")


# ═══════════════════════════════════════════════════════════════
# MAIN — CLI dispatch
# ═══════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(
        description="Paper Trading System — Composite Score Strategy",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python trader.py --init               Full data load & cache
  python trader.py --scan               Show current alerts
  python trader.py --scan --add         Scan & add to trades
  python trader.py --scan --watch       Auto-refresh every 3 min
  python trader.py --scan --watch --add Watch & auto-add
  python trader.py --update             Update finished matches
  python trader.py --report             Daily dashboard
  python trader.py --report --weekly    Weekly validation report
        """)

    parser.add_argument("--init", action="store_true",
                        help="Full data load, enrichment, scoring & cache")
    parser.add_argument("--scan", action="store_true",
                        help="Show current high-score alerts")
    parser.add_argument("--update", action="store_true",
                        help="Update finished match results in trades.csv")
    parser.add_argument("--report", action="store_true",
                        help="Daily dashboard report")
    parser.add_argument("--weekly", action="store_true",
                        help="Weekly validation report (use with --report)")
    parser.add_argument("--watch", action="store_true",
                        help="Auto-refresh scanner (use with --scan)")
    parser.add_argument("--add", action="store_true",
                        help="Auto-add scanned alerts to trades.csv")

    args = parser.parse_args()

    P("\n" + "=" * 70)
    P("  PAPER TRADING SYSTEM — Composite Score Strategy")
    P(f"  Account A: score >= {SCORE_THRESHOLD_A}")
    P(f"  Account B: score >= {SCORE_THRESHOLD_B}")
    P("=" * 70)

    if args.init:
        cmd_init()
    elif args.scan:
        if args.watch:
            cmd_watch(args)
        else:
            cmd_scan(args)
    elif args.update:
        cmd_update()
    elif args.report:
        cmd_report(args)
    else:
        parser.print_help()
        P("\n  Tip: Start with  python trader.py --init  to build the cache.")


if __name__ == "__main__":
    main()
