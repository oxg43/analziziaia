#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================
VALIDATION & EXTENSION FRAMEWORK
================================================================
Module 1: Statistical Validation (Wilson CI, power analysis)
Module 2: Power Analysis — how many days of data needed
Module 3: Paper Trading System (signals, tracking, reporting)
Module 4: Feature Engineering V2
Module 5: Ensemble Model (GBM + LR + RF + XGB + SHARP rules)
Module 6: Risk Management (Kelly, MC simulation, drawdown)
Module 7: Continuous Monitoring & Drift Detection
================================================================
"""

import os, sys, glob, warnings, gc, math, json, hashlib
from datetime import datetime, timedelta
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
from scipy import stats as sp_stats
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import pdist

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier, VotingClassifier,
    StackingClassifier,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import accuracy_score, log_loss, brier_score_loss
from sklearn.calibration import calibration_curve

warnings.filterwarnings('ignore')
pd.set_option('display.max_columns', 50)
pd.set_option('display.width', 220)
pd.set_option('display.float_format', '{:.4f}'.format)

# =============================================================================
# CONFIG
# =============================================================================
DATA_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(DATA_DIR, 'output')
PLOTS_DIR = os.path.join(OUTPUT_DIR, 'plots')
DATA_OUT_DIR = os.path.join(OUTPUT_DIR, 'data')
PAPER_DIR = os.path.join(OUTPUT_DIR, 'paper_trades')
REPORTS_DIR = os.path.join(OUTPUT_DIR, 'reports')

for d in [PLOTS_DIR, DATA_OUT_DIR, PAPER_DIR, REPORTS_DIR]:
    os.makedirs(d, exist_ok=True)

plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette('husl')
FIGSIZE = (14, 8)
DPI = 150

report_lines = []

def R(line=''):
    report_lines.append(line)

def P(msg, flush=True):
    print(msg, flush=flush)

def header(title):
    P(f"\n{'='*70}")
    P(f"  {title}")
    P(f"{'='*70}\n")

def subheader(title):
    P(f"\n--- {title} ---\n")

# =============================================================================
# DATA LOADING (same as deep_dive.py)
# =============================================================================
def load_master():
    """Load all cycle CSVs into master DataFrame."""
    header("LOADING RAW DATA")
    csv_files = sorted(glob.glob(os.path.join(DATA_DIR, '*.csv')))
    csv_files = [f for f in csv_files
                 if os.path.basename(f)[0].isdigit()
                 and 'summary' not in os.path.basename(f).lower()
                 and 'log' not in os.path.basename(f).lower()]
    P(f"  Found {len(csv_files)} cycle CSV files")

    frames = []
    errors = 0
    for i, fp in enumerate(csv_files):
        try:
            df = pd.read_csv(fp, sep=';', dtype=str)
            frames.append(df)
        except Exception:
            errors += 1
        if (i + 1) % 1000 == 0:
            P(f"  Loaded {i+1}/{len(csv_files)}...")
    P(f"  Loaded {len(frames)} files ({errors} errors)")

    P("  Concatenating...")
    master = pd.concat(frames, ignore_index=True)
    P(f"  Raw rows: {len(master):,}")

    if 'match_date' not in master.columns:
        master['match_date'] = None
    master['scraped_at'] = pd.to_datetime(master['scraped_at'], errors='coerce')
    mask_no_date = master['match_date'].isna() | (master['match_date'] == '')
    master.loc[mask_no_date, 'match_date'] = master.loc[mask_no_date, 'scraped_at'].dt.strftime('%Y-%m-%d')
    master['match_date'] = pd.to_datetime(master['match_date'], errors='coerce')
    for col in ['odds_1', 'odds_x', 'odds_2']:
        master[col] = pd.to_numeric(master[col], errors='coerce')
    master['kick_off_str'] = master['kick_off'].astype(str).str.strip()
    master['match_id'] = (master['match_date'].dt.strftime('%Y-%m-%d') + '|' +
                          master['kick_off_str'] + '|' +
                          master['home'].astype(str).str.strip() + '|' +
                          master['away'].astype(str).str.strip())
    ko_str = master['kick_off'].astype(str).str.strip()
    ko_parts = ko_str.str.split(':', n=1, expand=True)
    ko_h = pd.to_numeric(ko_parts[0], errors='coerce').fillna(0).astype(int)
    ko_m = pd.to_numeric(ko_parts[1], errors='coerce').fillna(0).astype(int)
    ko_td = pd.to_timedelta(ko_h, unit='h') + pd.to_timedelta(ko_m, unit='m')
    master['kick_off_dt'] = master['match_date'].dt.normalize() + ko_td
    master.loc[master['match_date'].isna(), 'kick_off_dt'] = pd.NaT
    master['time_to_ko_min'] = (master['kick_off_dt'] - master['scraped_at']).dt.total_seconds() / 60.0
    ttk = master['time_to_ko_min']
    conditions = [ttk.isna(), ttk > 360, ttk > 120, ttk > 30, ttk > -30]
    choices = ['unknown', 'early', 'mid', 'late', 'pre_match']
    master['phase'] = np.select(conditions, choices, default='post_match')
    master['status'] = master['status'].astype(str).str.strip().str.lower()
    master = master.sort_values(['match_id', 'scraped_at']).reset_index(drop=True)
    P(f"  Master ready: {len(master):,} rows, {master['match_id'].nunique():,} matches")
    return master


def load_match_df():
    path = os.path.join(DATA_DIR, 'output', 'data', 'match_analysis_final.csv')
    P(f"  Loading match_analysis_final.csv...")
    df = pd.read_csv(path)
    df['match_date'] = pd.to_datetime(df['match_date'], errors='coerce')
    P(f"  Loaded {len(df)} matches")
    return df


def parse_outcome(score):
    try:
        parts = str(score).split('-')
        h, a = int(parts[0].strip()), int(parts[1].strip())
        return '1' if h > a else ('X' if h == a else '2')
    except:
        return None


def parse_goals(score):
    try:
        parts = str(score).split('-')
        return int(parts[0].strip()) + int(parts[1].strip())
    except:
        return None


def get_finished(match_df):
    fin = match_df[match_df['status'] == 'finished'].copy()
    fin = fin[fin['score'].notna() & (fin['score'] != '') & (fin['score'] != 'nan')]
    if 'actual_outcome' not in fin.columns:
        fin['actual_outcome'] = fin['score'].apply(parse_outcome)
    if 'total_goals' not in fin.columns:
        fin['total_goals'] = fin['score'].apply(parse_goals)
    fin = fin[fin['actual_outcome'].notna()].copy()
    return fin


def get_predicted_outcome(row):
    changes = {
        '1': row.get('change_pct_1', 0) or 0,
        'X': row.get('change_pct_x', 0) or 0,
        '2': row.get('change_pct_2', 0) or 0,
    }
    min_key = min(changes, key=changes.get)
    return min_key if changes[min_key] < 0 else None


# =============================================================================
# MODULE 1: STATISTICAL VALIDATION
# =============================================================================

def wilson_ci(successes, n, z=1.96):
    """Wilson score confidence interval for a proportion."""
    if n == 0:
        return 0.0, 0.0
    p_hat = successes / n
    denom = 1 + z**2 / n
    centre = (p_hat + z**2 / (2 * n)) / denom
    margin = z / denom * math.sqrt(p_hat * (1 - p_hat) / n + z**2 / (4 * n**2))
    return max(0, centre - margin), min(1, centre + margin)


def cohens_h(p1, p2):
    """Cohen's h for comparing two proportions."""
    return 2 * (math.asin(math.sqrt(p1)) - math.asin(math.sqrt(p2)))


def min_n_for_significance(observed_p, null_p=1/3, alpha=0.05, power=0.80):
    """Minimum N to detect difference from null_p at given power,
    using normal approximation to binomial (two-sided)."""
    if observed_p <= null_p:
        return float('inf')
    h = abs(cohens_h(observed_p, null_p))
    if h < 1e-10:
        return float('inf')
    z_alpha = sp_stats.norm.ppf(1 - alpha / 2)
    z_beta = sp_stats.norm.ppf(power)
    n = ((z_alpha + z_beta) / h) ** 2
    return int(math.ceil(n))


def binomial_pvalue(successes, n, null_p=1/3):
    """Two-sided p-value: H0 = accuracy == null_p."""
    if n == 0:
        return 1.0
    pval = sp_stats.binomtest(successes, n, null_p, alternative='greater').pvalue
    return pval


def stat_validation(match_df, finished):
    header("MODULE 1: STATISTICAL VALIDATION")
    R("=" * 70)
    R("MODULE 1: STATISTICAL VALIDATION")
    R("=" * 70)

    null_p = 1 / 3  # random 1X2

    results = []

    def add_result(name, n, accuracy_frac, null=null_p):
        successes = int(round(accuracy_frac * n))
        ci_lo, ci_hi = wilson_ci(successes, n)
        pval = binomial_pvalue(successes, n, null)
        sig = "YES" if pval < 0.05 else "NO"
        h = cohens_h(accuracy_frac, null) if accuracy_frac > null else 0.0
        need_n = min_n_for_significance(accuracy_frac, null) if accuracy_frac > null else float('inf')
        need_n_str = str(need_n) if need_n < 100000 else "∞"
        results.append({
            'Signal': name,
            'N': n,
            'Accuracy': f"{accuracy_frac*100:.1f}%",
            'CI_95_lo': f"{ci_lo*100:.1f}%",
            'CI_95_hi': f"{ci_hi*100:.1f}%",
            'p_value': pval,
            'Significant': sig,
            'Cohens_h': h,
            'Need_N': need_n_str,
        })

    # 1. SHARP_MONEY overall
    sharp = finished[finished['classification'] == 'SHARP_MONEY']
    if 'predicted' not in sharp.columns:
        sharp = sharp.copy()
        sharp['predicted'] = sharp.apply(get_predicted_outcome, axis=1)
    sharp_pred = sharp[sharp['predicted'].notna()]
    sharp_correct = (sharp_pred['predicted'] == sharp_pred['actual_outcome']).sum()
    n_sharp = len(sharp_pred)
    add_result("SHARP overall", n_sharp, sharp_correct / n_sharp if n_sharp > 0 else 0)

    # 2. Combo filter (SHARP + odds>1.80 + move>5% + late/pre_match)
    combo = sharp_pred.copy()
    max_chg = combo[['change_pct_1', 'change_pct_x', 'change_pct_2']].abs().max(axis=1)
    combo_odds_col = None
    for c in ['close_1', 'close_x', 'close_2']:
        if c in combo.columns:
            break
    # Get predicted odds
    def _get_pred_odds(row):
        p = row.get('predicted', '')
        if p == '1': return row.get('close_1', np.nan)
        elif p == 'X': return row.get('close_x', np.nan)
        elif p == '2': return row.get('close_2', np.nan)
        return np.nan
    combo['pred_odds'] = combo.apply(_get_pred_odds, axis=1)
    combo['pred_odds'] = pd.to_numeric(combo['pred_odds'], errors='coerce')

    # Phase from master would be ideal; approximate using timing if available
    has_phase = 'phase' in combo.columns
    mask_combo = (combo['pred_odds'] > 1.80) & (max_chg > 5)
    if has_phase:
        mask_combo = mask_combo & combo['phase'].isin(['late', 'pre_match'])
    combo_filt = combo[mask_combo]
    n_combo = len(combo_filt)
    combo_correct = (combo_filt['predicted'] == combo_filt['actual_outcome']).sum() if n_combo > 0 else 0
    add_result("Combo filter", n_combo, combo_correct / n_combo if n_combo > 0 else 0)

    # 3. Pomaci 12%+
    big_move = sharp_pred[max_chg[sharp_pred.index] >= 12]
    n_big = len(big_move)
    big_correct = (big_move['predicted'] == big_move['actual_outcome']).sum() if n_big > 0 else 0
    add_result("SHARP 12%+ moves", n_big, big_correct / n_big if n_big > 0 else 0)

    # 4. Per-liga accuracies (from deep-dive results)
    liga_results = {
        'Ligue 2 (GBM)': (62, 0.919),
        'Paulista (GBM)': (21, 1.000),
        'PL (GBM)': (137, 0.562),
        'Division 2 (GBM)': (34, 0.853),
        'Liga MX Women (GBM)': (27, 0.704),
    }
    for name, (n, acc) in liga_results.items():
        add_result(name, n, acc)

    # 5. GBM walk-forward per-week
    wf_weeks = [
        ('WF Week 7', 2894, 0.496),
        ('WF Week 8', 2872, 0.514),
        ('WF Week 9', 382, 0.623),
        ('WF Week 10', 31, 0.806),
    ]
    for name, n, acc in wf_weeks:
        add_result(name, n, acc)

    # 6. Cluster accuracy
    add_result("Cluster 0 accuracy", 15539, 0.363)
    add_result("Cluster 1 accuracy", 1885, 0.437)

    # 7. Backtest strategies
    add_result("S1: Follow SHARP", 4, 0.750)
    add_result("S2: LATE SHARP", 18, 0.333)
    add_result("S5: Contrarian TRAP", 3, 0.667)

    # Print table
    subheader("Validation Results Table")
    R("\n--- Validation Results ---")
    tbl_header = f"{'Signal':<25} {'N':>6} {'Accuracy':>9} {'95% CI':>17} {'p-value':>10} {'Sig?':>5} {'Cohen h':>8} {'Need N':>8}"
    P(tbl_header)
    R(tbl_header)
    sep = "-" * len(tbl_header)
    P(sep); R(sep)
    for r in results:
        ci_str = f"[{r['CI_95_lo']}, {r['CI_95_hi']}]"
        pval_str = f"{r['p_value']:.4f}" if r['p_value'] >= 0.0001 else "<0.0001"
        line = f"{r['Signal']:<25} {r['N']:>6} {r['Accuracy']:>9} {ci_str:>17} {pval_str:>10} {r['Significant']:>5} {r['Cohens_h']:>8.3f} {r['Need_N']:>8}"
        P(line); R(line)

    # Save CSV
    res_df = pd.DataFrame(results)
    res_df.to_csv(os.path.join(DATA_OUT_DIR, 'statistical_validation.csv'), index=False)
    P("\n  statistical_validation.csv saved")

    # Summary interpretation
    P("\n  === INTERPRETACIJA ===")
    R("\n=== INTERPRETACIJA ===")
    sig_count = sum(1 for r in results if r['Significant'] == 'YES')
    total = len(results)
    P(f"  Od {total} testiranih signala, {sig_count} je statistički značajno (p<0.05)")
    R(f"Od {total} testiranih signala, {sig_count} je statistički značajno (p<0.05)")

    small_n = [r for r in results if r['N'] < 30]
    if small_n:
        names = [r['Signal'] for r in small_n]
        P(f"  UPOZORENJE: Premali uzorci (N<30): {', '.join(names)}")
        R(f"UPOZORENJE: Premali uzorci (N<30): {', '.join(names)}")

    P("  Module 1 complete.\n")
    return results


# =============================================================================
# MODULE 2: POWER ANALYSIS
# =============================================================================
def power_analysis(match_df, finished):
    header("MODULE 2: POWER ANALYSIS — KOLIKO PODATAKA TREBAM")
    R("\n" + "=" * 70)
    R("MODULE 2: POWER ANALYSIS")
    R("=" * 70)

    # Current rates
    n_days = 7
    total_matches = len(match_df)
    total_finished = len(finished)
    sharp_all = finished[finished['classification'] == 'SHARP_MONEY']
    n_sharp = len(sharp_all)

    matches_per_day = total_matches / n_days
    finished_per_day = total_finished / n_days
    sharp_per_day = n_sharp / n_days

    P(f"  Trenutna stopa (prosjek po danu):")
    P(f"    Mečevi ukupno: {matches_per_day:.0f}/dan")
    P(f"    Završeni: {finished_per_day:.0f}/dan")
    P(f"    SHARP detekcije: {sharp_per_day:.1f}/dan")
    R(f"\nTrenutne stope:")
    R(f"  Mečevi: {matches_per_day:.0f}/dan")
    R(f"  Završeni: {finished_per_day:.0f}/dan")
    R(f"  SHARP: {sharp_per_day:.1f}/dan")

    # For various strategies, calculate required N and days
    strategies = [
        ("SHARP overall (5pp edge)", 0.383, 1/3, sharp_per_day),
        ("SHARP overall (10pp edge)", 0.433, 1/3, sharp_per_day),
        ("SHARP overall (15pp edge)", 0.483, 1/3, sharp_per_day),
        ("Combo filter (10pp edge)", 0.433, 1/3, sharp_per_day * 0.3),
        ("GBM all finished (5pp edge)", 0.383, 1/3, finished_per_day),
        ("GBM all finished (10pp edge)", 0.433, 1/3, finished_per_day),
        ("Any signal (5pp edge)", 0.383, 1/3, finished_per_day * 0.1),
    ]

    subheader("Required Data for Each Strategy")
    R("\n--- Potreban N i dani scrapanja ---")
    pa_header = f"{'Strategija':<35} {'Obs. p':>7} {'Null p':>7} {'Need N':>8} {'Signals/d':>10} {'Dani':>8}"
    P(pa_header); R(pa_header)
    sep = "-" * len(pa_header)
    P(sep); R(sep)

    pa_results = []
    for name, obs_p, null, rate in strategies:
        n_needed = min_n_for_significance(obs_p, null)
        if rate > 0 and n_needed < 100000:
            days = math.ceil(n_needed / rate)
        else:
            days = float('inf')
        days_str = str(days) if days < 10000 else "∞"
        n_str = str(n_needed) if n_needed < 100000 else "∞"
        line = f"{name:<35} {obs_p*100:>6.1f}% {null*100:>6.1f}% {n_str:>8} {rate:>10.1f} {days_str:>8}"
        P(line); R(line)
        pa_results.append({'strategy': name, 'obs_p': obs_p, 'null_p': null,
                           'need_n': n_needed, 'rate_per_day': rate, 'days': days})

    # Per-league validation
    subheader("Per-Liga Validacija (Top 10)")
    R("\n--- Per-liga validacija ---")
    league_counts = match_df['league'].value_counts().head(10)
    P(f"  Za 80% power s 5pp edge (p=0.383 vs random 0.333), N={min_n_for_significance(0.383, 1/3)}")
    R(f"N za 5pp edge: {min_n_for_significance(0.383, 1/3)}")
    n_needed_5pp = min_n_for_significance(0.383, 1/3)

    pl_header = f"{'Liga':<35} {'Mečeva/7d':>10} {'Na dan':>8} {'Dani za N':>10}"
    P(pl_header); R(pl_header)
    P("-" * len(pl_header)); R("-" * len(pl_header))
    for lg, cnt in league_counts.items():
        per_day = cnt / n_days
        days_needed = math.ceil(n_needed_5pp / per_day) if per_day > 0 else float('inf')
        days_str = str(days_needed) if days_needed < 10000 else "∞"
        line = f"{str(lg):<35} {cnt:>10} {per_day:>8.1f} {days_str:>10}"
        P(line); R(line)

    # Summary
    P(f"\n  === ZAKLJUČAK ===")
    R(f"\n=== ZAKLJUČAK ===")
    P(f"  Za pouzdanu validaciju SHARP signala (5pp edge, p<0.05, power=0.80):")
    P(f"    Potrebno: ~{n_needed_5pp} SHARP oklada")
    P(f"    Sa {sharp_per_day:.1f} SHARP detekcija/dan → ~{math.ceil(n_needed_5pp/sharp_per_day)} dana")
    R(f"Za SHARP validaciju: ~{n_needed_5pp} oklada = ~{math.ceil(n_needed_5pp/sharp_per_day)} dana scrapanja")

    P(f"  Za GBM validaciju na svim mečevima (5pp edge):")
    P(f"    Potrebno: ~{n_needed_5pp} oklada")
    P(f"    Sa {finished_per_day:.0f} završenih/dan → ~{math.ceil(n_needed_5pp/finished_per_day)} dana")
    R(f"Za GBM validaciju: ~{n_needed_5pp} oklada = ~{math.ceil(n_needed_5pp/finished_per_day)} dana scrapanja")

    P("  Module 2 complete.\n")
    return pa_results


# =============================================================================
# MODULE 3: PAPER TRADING SYSTEM
# =============================================================================

def compute_confidence_score(row, league_sharp_acc, league_match_counts):
    """Compute composite confidence score (0-100) for a signal."""
    score = 0

    # +20 if SHARP classification
    if row.get('classification', '') == 'SHARP_MONEY':
        score += 20

    # +15 if movement >8%
    max_chg = max(abs(row.get('change_pct_1', 0) or 0),
                  abs(row.get('change_pct_x', 0) or 0),
                  abs(row.get('change_pct_2', 0) or 0))
    if max_chg > 8:
        score += 15

    # +15 if late/pre_match phase
    phase = row.get('phase', '')
    if phase in ('late', 'pre_match'):
        score += 15

    # +10 if predicted odds > 1.80 and < 4.00
    pred = row.get('predicted', '')
    pred_odds = np.nan
    if pred == '1':
        pred_odds = row.get('close_1', np.nan)
    elif pred == 'X':
        pred_odds = row.get('close_x', np.nan)
    elif pred == '2':
        pred_odds = row.get('close_2', np.nan)
    try:
        pred_odds = float(pred_odds)
    except (ValueError, TypeError):
        pred_odds = np.nan
    if not np.isnan(pred_odds) and 1.80 < pred_odds < 4.00:
        score += 10

    # +10 if GBM agrees with SHARP direction
    gbm_pred = row.get('gbm_pred', '')
    if gbm_pred and pred and gbm_pred == pred:
        score += 10

    # +10 if cluster 1
    cluster = row.get('cluster', -1)
    try:
        cluster = int(float(cluster))
    except (ValueError, TypeError):
        cluster = -1
    if cluster == 1:
        score += 10

    # +10 if league has >55% historical SHARP accuracy
    league = row.get('league', '')
    if league in league_sharp_acc and league_sharp_acc[league] > 0.55:
        score += 10

    # +10 if overround stable (change < 1pp)
    or_change = abs(row.get('overround_change', 0) or 0)
    if or_change < 1.0:
        score += 10

    # -20 if exotic league (< 10 matches)
    if league in league_match_counts and league_match_counts[league] < 10:
        score -= 20

    # -15 if TRAP_SNAPBACK on same match
    cls = row.get('classification', '')
    if cls == 'TRAP_SNAPBACK':
        score -= 15
    # Also check per-outcome classifications
    for c in ['class_1', 'class_x', 'class_2']:
        if row.get(c, '') == 'TRAP_SNAPBACK':
            score -= 5

    return max(0, min(100, score))


def paper_trading_system(match_df, finished, master_df):
    header("MODULE 3: PAPER TRADING SYSTEM")
    R("\n" + "=" * 70)
    R("MODULE 3: PAPER TRADING SYSTEM")
    R("=" * 70)

    # Pre-compute league stats
    league_sharp_acc = {}
    league_match_counts = {}
    sharp_fin = finished[finished['classification'] == 'SHARP_MONEY'].copy()
    if 'predicted' not in sharp_fin.columns:
        sharp_fin['predicted'] = sharp_fin.apply(get_predicted_outcome, axis=1)
    sharp_pred = sharp_fin[sharp_fin['predicted'].notna()]
    sharp_pred = sharp_pred.copy()
    sharp_pred['correct'] = sharp_pred['predicted'] == sharp_pred['actual_outcome']

    for lg, grp in sharp_pred.groupby('league'):
        if len(grp) >= 3:
            league_sharp_acc[lg] = grp['correct'].mean()
    for lg, cnt in match_df['league'].value_counts().items():
        league_match_counts[lg] = cnt

    # ── 3a. Signal Generator ──
    subheader("3a. Signal Generator")
    R("\n--- 3a. Signal Generator ---")

    # All upcoming/unfinished but with some movement
    upcoming = match_df[match_df['status'] != 'finished'].copy()
    if len(upcoming) == 0:
        upcoming = match_df.copy()  # demo mode: use all data
        P("  [INFO] Nema upcoming mečeva, koristim sve za demo")

    # Detect SHARP, compute predicted outcome
    if 'predicted' not in upcoming.columns:
        upcoming['predicted'] = upcoming.apply(get_predicted_outcome, axis=1)
    upcoming = upcoming[upcoming['predicted'].notna()].copy()

    # Add confidence score
    upcoming['confidence'] = upcoming.apply(
        lambda row: compute_confidence_score(row, league_sharp_acc, league_match_counts), axis=1
    )

    # Filter confidence >= 60
    signals = upcoming[upcoming['confidence'] >= 60].copy()
    P(f"  Total upcoming with prediction: {len(upcoming)}")
    P(f"  Signals with confidence >= 60: {len(signals)}")
    R(f"Upcoming s predikcijom: {len(upcoming)}")
    R(f"Signali (confidence>=60): {len(signals)}")

    # Compute Kelly stake for each signal
    def kelly_stake(row):
        odds = np.nan
        pred = row.get('predicted', '')
        if pred == '1':
            odds = row.get('close_1', np.nan)
        elif pred == 'X':
            odds = row.get('close_x', np.nan)
        elif pred == '2':
            odds = row.get('close_2', np.nan)
        try:
            odds = float(odds)
        except (ValueError, TypeError):
            return 0.0
        if np.isnan(odds) or odds <= 1:
            return 0.0
        # Use confidence as proxy for win probability
        p = row['confidence'] / 100 * 0.7  # scale confidence to probability
        p = max(0.20, min(0.70, p))  # bound
        b = odds - 1
        f_kelly = (b * p - (1 - p)) / b
        return max(0, f_kelly / 2)  # half kelly

    signals['kelly_frac'] = signals.apply(kelly_stake, axis=1)

    # Generate pick list sorted by confidence
    if len(signals) > 0:
        pick_cols = ['match_id', 'home', 'away', 'league', 'match_date',
                     'predicted', 'confidence', 'kelly_frac', 'classification']
        available = [c for c in pick_cols if c in signals.columns]
        pick_list = signals.nlargest(30, 'confidence')[available]

        P("\n  Top 30 Pick List:")
        R("\nTop 30 Pick List:")
        for i, (_, row) in enumerate(pick_list.iterrows(), 1):
            pred_odds_val = ''
            pred = row.get('predicted', '')
            if pred == '1':
                pred_odds_val = signals.loc[row.name, 'close_1'] if 'close_1' in signals.columns else ''
            elif pred == 'X':
                pred_odds_val = signals.loc[row.name, 'close_x'] if 'close_x' in signals.columns else ''
            elif pred == '2':
                pred_odds_val = signals.loc[row.name, 'close_2'] if 'close_2' in signals.columns else ''
            try:
                pred_odds_val = f"{float(pred_odds_val):.2f}"
            except:
                pred_odds_val = "N/A"
            line = (f"  #{i:>2} Conf={row.get('confidence',0):>3.0f} | "
                    f"{str(row.get('home',''))[:20]} vs {str(row.get('away',''))[:20]} | "
                    f"{str(row.get('league',''))[:25]} | "
                    f"Pred={pred} @ {pred_odds_val} | "
                    f"Kelly={row.get('kelly_frac',0)*100:.1f}% | "
                    f"Class={row.get('classification','')}")
            P(line); R(line)
    else:
        P("  Nema signala s confidence >= 60")
        R("Nema signala s confidence >= 60")

    # ── 3b. Bet Tracker ──
    subheader("3b. Bet Tracker — Paper Trades")
    R("\n--- 3b. Bet Tracker ---")

    paper_path = os.path.join(PAPER_DIR, 'paper_trades.csv')
    # Generate paper trades from signals with known outcomes (for historical validation)
    finished_ids = set(finished['match_id'].tolist())

    pt_records = []
    bankroll = 10000.0
    for _, row in signals.iterrows():
        mid = row.get('match_id', '')
        pred = row.get('predicted', '')
        odds_val = np.nan
        if pred == '1':
            odds_val = row.get('close_1', np.nan)
        elif pred == 'X':
            odds_val = row.get('close_x', np.nan)
        elif pred == '2':
            odds_val = row.get('close_2', np.nan)
        try:
            odds_val = float(odds_val)
        except (ValueError, TypeError):
            odds_val = np.nan
        if np.isnan(odds_val) or odds_val <= 1:
            continue

        kelly_f = row.get('kelly_frac', 0)
        stake = bankroll * kelly_f
        stake = min(stake, bankroll * 0.10)  # cap at 10%

        # Check result if available
        actual = row.get('actual_outcome', '')
        if pd.isna(actual) or actual == '':
            # Try from finished
            match_fin = finished[finished['match_id'] == mid]
            if len(match_fin) > 0:
                actual = match_fin.iloc[0].get('actual_outcome', '')

        pl = 0.0
        result_str = 'pending'
        if actual and actual == pred:
            pl = stake * (odds_val - 1)
            result_str = 'WIN'
        elif actual and actual != '' and not pd.isna(actual):
            pl = -stake
            result_str = 'LOSS'

        bankroll += pl

        pt_records.append({
            'date': str(row.get('match_date', ''))[:10],
            'match_id': mid,
            'home': row.get('home', ''),
            'away': row.get('away', ''),
            'league': row.get('league', ''),
            'signal_type': row.get('classification', ''),
            'predicted_outcome': pred,
            'odds_at_signal': round(odds_val, 2),
            'kelly_stake_pct': round(kelly_f * 100, 2),
            'stake_eur': round(stake, 2),
            'actual_result': result_str,
            'profit_loss': round(pl, 2),
            'cumulative_bankroll': round(bankroll, 2),
            'confidence': row.get('confidence', 0),
        })

    pt_df = pd.DataFrame(pt_records)
    if len(pt_df) > 0:
        pt_df.to_csv(paper_path, index=False)
        P(f"  Paper trades saved: {len(pt_df)} records")
        R(f"Paper trades: {len(pt_df)} records")

        # Running stats
        resolved = pt_df[pt_df['actual_result'].isin(['WIN', 'LOSS'])]
        if len(resolved) > 0:
            wins = (resolved['actual_result'] == 'WIN').sum()
            total = len(resolved)
            win_rate = wins / total * 100
            total_pl = resolved['profit_loss'].sum()
            total_staked = resolved['stake_eur'].sum()
            roi = (total_pl / total_staked * 100) if total_staked > 0 else 0
            P(f"  Resolved: {total} bets, Win rate: {win_rate:.1f}%, ROI: {roi:+.1f}%, P/L: {total_pl:+.0f}€")
            R(f"Resolved: {total} bets, Win rate: {win_rate:.1f}%, ROI: {roi:+.1f}%, P/L: {total_pl:+.0f}€")
    else:
        P("  Nema paper trades za generirati")
        R("Nema paper trades")

    # ── 3c. Daily Report ──
    subheader("3c. Daily Report")
    R("\n--- 3c. Daily Report ---")

    today = datetime.now().strftime('%Y-%m-%d')
    report_path = os.path.join(REPORTS_DIR, f'daily_report_{today}.txt')

    rpt = []
    rpt.append(f"=== DAILY REPORT — {today} ===\n")

    # Today's signals
    if len(signals) > 0:
        today_signals = signals[signals['match_date'].astype(str).str[:10] == today]
        rpt.append(f"Novi signali danas: {len(today_signals)}")
    else:
        rpt.append("Novi signali danas: 0")

    # Yesterday results
    if len(pt_df) > 0:
        yesterday = (datetime.now() - timedelta(days=1)).strftime('%Y-%m-%d')
        yesterday_bets = pt_df[pt_df['date'] == yesterday]
        if len(yesterday_bets) > 0:
            rpt.append(f"\nJučerašnji rezultati ({len(yesterday_bets)} oklada):")
            for _, bet in yesterday_bets.iterrows():
                rpt.append(f"  {bet['home']} vs {bet['away']} | {bet['predicted_outcome']} @ {bet['odds_at_signal']} -> {bet['actual_result']} ({bet['profit_loss']:+.0f}€)")

    # Cumulative stats
    if len(pt_df) > 0 and 'cumulative_bankroll' in pt_df.columns:
        resolved = pt_df[pt_df['actual_result'].isin(['WIN', 'LOSS'])]
        if len(resolved) > 0:
            final_br = resolved['cumulative_bankroll'].iloc[-1]
            peak = resolved['cumulative_bankroll'].max()
            dd = (peak - final_br) / peak * 100 if peak > 0 else 0
            wins = (resolved['actual_result'] == 'WIN').sum()
            win_rate = wins / len(resolved) * 100
            rpt.append(f"\nKumulativne statistike:")
            rpt.append(f"  Ukupno oklada: {len(resolved)}")
            rpt.append(f"  Win rate: {win_rate:.1f}%")
            rpt.append(f"  Bankroll: {final_br:,.0f}€")
            rpt.append(f"  Current drawdown: {dd:.1f}%")

            # Alerts
            if dd > 20:
                rpt.append(f"\n  ⚠ ALERT: Drawdown {dd:.1f}% > 20%!")
            # Break-even check: at avg odds ~2.50, break-even ≈ 40%
            if win_rate < 40:
                rpt.append(f"\n  ⚠ ALERT: Win rate {win_rate:.1f}% ispod break-even!")

    report_text = "\n".join(rpt)
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report_text)
    P(f"  Daily report saved: {report_path}")
    R(f"Daily report: {report_path}")
    P(report_text)
    R(report_text)

    # ── 3d. Confidence Distribution ──
    subheader("3d. Confidence Score Distribution")
    R("\n--- 3d. Confidence Distribution ---")
    if len(upcoming) > 0 and 'confidence' in upcoming.columns:
        bins = [0, 20, 40, 60, 80, 100]
        labels = ['0-20', '20-40', '40-60', '60-80', '80-100']
        upcoming['conf_bin'] = pd.cut(upcoming['confidence'], bins=bins, labels=labels, include_lowest=True)
        dist = upcoming['conf_bin'].value_counts().sort_index()
        P("  Confidence distribution:")
        R("\nConfidence distribution:")
        for b, cnt in dist.items():
            pct = cnt / len(upcoming) * 100
            bar = '█' * int(pct)
            line = f"    {b:>8}: {cnt:>6} ({pct:>5.1f}%) {bar}"
            P(line); R(line)

    # Equity curve plot
    if len(pt_df) > 0:
        resolved = pt_df[pt_df['actual_result'].isin(['WIN', 'LOSS'])]
        if len(resolved) >= 3:
            fig, ax = plt.subplots(figsize=FIGSIZE)
            ax.plot(range(len(resolved)), resolved['cumulative_bankroll'].values, 'b-', linewidth=2)
            ax.axhline(y=10000, color='grey', linestyle='--', alpha=0.5, label='Start')
            ax.set_xlabel('Bet #')
            ax.set_ylabel('Bankroll (€)')
            ax.set_title('Paper Trading — Equity Curve')
            ax.legend()
            plt.tight_layout()
            plt.savefig(os.path.join(PLOTS_DIR, 'paper_equity_curve.png'), dpi=DPI)
            plt.close()
            P("  [PLOT] paper_equity_curve.png saved")

    P("  Module 3 complete.\n")
    return signals, pt_df


# =============================================================================
# MODULE 4: FEATURE ENGINEERING V2
# =============================================================================
def feature_engineering_v2(match_df, finished, master_df):
    header("MODULE 4: FEATURE ENGINEERING V2")
    R("\n" + "=" * 70)
    R("MODULE 4: FEATURE ENGINEERING V2")
    R("=" * 70)

    df = finished.copy()
    df = df.sort_values('match_date').reset_index(drop=True)

    # Pre-compute league statistics
    league_stats = {}
    for lg, grp in df.groupby('league'):
        league_stats[lg] = {
            'avg_vol_1': grp['volatility_1'].mean() if 'volatility_1' in grp.columns else 0,
            'avg_vol_x': grp['volatility_x'].mean() if 'volatility_x' in grp.columns else 0,
            'avg_vol_2': grp['volatility_2'].mean() if 'volatility_2' in grp.columns else 0,
            'count': len(grp),
        }
    # SHARP accuracy per league
    sharp_lg = df[df['classification'] == 'SHARP_MONEY'].copy()
    if 'predicted' not in sharp_lg.columns:
        sharp_lg['predicted'] = sharp_lg.apply(get_predicted_outcome, axis=1)
    sharp_lg = sharp_lg[sharp_lg['predicted'].notna()]
    sharp_lg['correct'] = sharp_lg['predicted'] == sharp_lg['actual_outcome']
    league_sharp_acc = {}
    for lg, grp in sharp_lg.groupby('league'):
        if len(grp) >= 2:
            league_sharp_acc[lg] = grp['correct'].mean()

    n_before = len([c for c in df.columns if c not in ['match_id', 'home', 'away', 'league', 'match_date',
                                                         'status', 'score', 'actual_outcome', 'total_goals',
                                                         'predicted', 'correct', 'target']])

    # ── Odds-based features ──
    subheader("4.1 Odds-Based Features")
    R("\n--- 4.1 Odds-Based ---")
    for col in ['close_1', 'close_x', 'close_2', 'open_1', 'open_x', 'open_2']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    if 'close_1' in df.columns and 'close_2' in df.columns:
        df['favorite_odds'] = df[['close_1', 'close_2']].min(axis=1)
        df['underdog_odds'] = df[['close_1', 'close_2']].max(axis=1)
        df['odds_ratio'] = np.where(df['close_2'] > 0, df['close_1'] / df['close_2'].replace(0, 0.001), 0)
    if 'close_x' in df.columns and 'close_1' in df.columns and 'close_2' in df.columns:
        df['draw_distance'] = (df['close_x'] - (df['close_1'] + df['close_2']) / 2).abs()
        ip1 = 1 / df['close_1'].replace(0, np.inf)
        ipx = 1 / df['close_x'].replace(0, np.inf)
        ip2 = 1 / df['close_2'].replace(0, np.inf)
        df['implied_prob_sum'] = ip1 + ipx + ip2
    new_odds = [c for c in ['favorite_odds', 'underdog_odds', 'odds_ratio', 'draw_distance', 'implied_prob_sum']
                if c in df.columns]
    P(f"  Novih odds feature-ova: {len(new_odds)}")
    R(f"Odds features: {len(new_odds)}")

    # ── Movement-based features ──
    subheader("4.2 Movement-Based Features")
    R("\n--- 4.2 Movement-Based ---")
    for suffix in ['1', 'x', '2']:
        chg_col = f'change_pct_{suffix}'
        nc_col = f'n_changes_{suffix}'
        ndc_col = f'n_direction_changes_{suffix}'
        if chg_col in df.columns and nc_col in df.columns:
            nc = df[nc_col].replace(0, 1).fillna(1)
            df[f'sharp_intensity_{suffix}'] = df[chg_col].abs() / nc
        if ndc_col in df.columns and nc_col in df.columns:
            nc = df[nc_col].replace(0, 1).fillna(1)
            df[f'consistency_score_{suffix}'] = 1 - (df[ndc_col].fillna(0) / nc)

    # Movement agreement: do all outcomes move consistently?
    if all(c in df.columns for c in ['change_pct_1', 'change_pct_x', 'change_pct_2']):
        sign1 = np.sign(df['change_pct_1'].fillna(0))
        signx = np.sign(df['change_pct_x'].fillna(0))
        sign2 = np.sign(df['change_pct_2'].fillna(0))
        df['movement_agreement'] = ((sign1 == signx).astype(int) +
                                    (signx == sign2).astype(int) +
                                    (sign1 == sign2).astype(int)) / 3.0
        abs_changes = df[['change_pct_1', 'change_pct_x', 'change_pct_2']].abs().fillna(0)
        # safe idxmax: fill 0 so no all-NA rows
        df['strongest_signal'] = abs_changes.idxmax(axis=1).map({
            'change_pct_1': 0, 'change_pct_x': 1, 'change_pct_2': 2
        }).fillna(0).astype(int)
        total_abs = abs_changes.sum(axis=1).replace(0, 1)
        df['relative_move_1'] = abs_changes['change_pct_1'] / total_abs
        df['relative_move_x'] = abs_changes['change_pct_x'] / total_abs
        df['relative_move_2'] = abs_changes['change_pct_2'] / total_abs
        df['max_abs_change'] = abs_changes.max(axis=1)

    new_move = [c for c in df.columns if 'sharp_intensity' in c or 'consistency_score' in c
                or c in ['movement_agreement', 'strongest_signal', 'relative_move_1',
                          'relative_move_x', 'relative_move_2', 'max_abs_change']]
    P(f"  Novih movement feature-ova: {len(new_move)}")
    R(f"Movement features: {len(new_move)}")

    # ── Liga-based features ──
    subheader("4.3 Liga-Based Features")
    R("\n--- 4.3 Liga-Based ---")
    df['league_avg_volatility'] = df['league'].map(
        lambda lg: (league_stats.get(lg, {}).get('avg_vol_1', 0) +
                    league_stats.get(lg, {}).get('avg_vol_x', 0) +
                    league_stats.get(lg, {}).get('avg_vol_2', 0)) / 3
    )
    df['league_sharp_accuracy'] = df['league'].map(lambda lg: league_sharp_acc.get(lg, 0.0))
    df['league_match_count'] = df['league'].map(lambda lg: league_stats.get(lg, {}).get('count', 0))
    df['is_exotic'] = (df['league_match_count'] < 30).astype(int)
    P(f"  Liga features: league_avg_volatility, league_sharp_accuracy, league_match_count, is_exotic")
    R(f"Liga features: 4")

    # ── Time-based features ──
    subheader("4.4 Time-Based Features")
    R("\n--- 4.4 Time-Based ---")
    if 'match_date' in df.columns:
        df['day_of_week'] = df['match_date'].dt.dayofweek
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
    if 'n_snapshots' in df.columns:
        df['n_snapshots'] = pd.to_numeric(df['n_snapshots'], errors='coerce').fillna(0)
        df['total_monitoring_hours'] = df['n_snapshots'] * 15 / 60  # ~15 min per snapshot estimate
    P(f"  Time features: day_of_week, is_weekend, total_monitoring_hours")
    R(f"Time features: 3")

    # ── Summary ──
    all_new = new_odds + new_move + [
        'league_avg_volatility', 'league_sharp_accuracy', 'league_match_count', 'is_exotic',
        'day_of_week', 'is_weekend',
    ]
    if 'total_monitoring_hours' in df.columns:
        all_new.append('total_monitoring_hours')
    all_new = [c for c in all_new if c in df.columns]

    P(f"\n  Ukupno novih feature-ova: {len(all_new)}")
    R(f"\nUkupno novih features: {len(all_new)}")
    P(f"  Feature lista: {all_new}")
    R(f"Features: {all_new}")

    # Save enhanced dataset
    out_path = os.path.join(DATA_OUT_DIR, 'match_features_v2.csv')
    df.to_csv(out_path, index=False)
    P(f"  match_features_v2.csv saved ({len(df)} rows, {len(df.columns)} cols)")
    R(f"Saved: {len(df)} rows, {len(df.columns)} cols")

    P("  Module 4 complete.\n")
    return df, all_new


# =============================================================================
# MODULE 5: ENSEMBLE MODEL
# =============================================================================
def ensemble_model(df_enhanced, new_features):
    header("MODULE 5: ENSEMBLE MODEL")
    R("\n" + "=" * 70)
    R("MODULE 5: ENSEMBLE MODEL")
    R("=" * 70)

    # Prepare data
    base_features = [
        'change_pct_1', 'change_pct_x', 'change_pct_2',
        'volatility_1', 'volatility_x', 'volatility_2',
        'n_changes_1', 'n_changes_x', 'n_changes_2',
        'n_direction_changes_1', 'n_direction_changes_x', 'n_direction_changes_2',
        'impl_prob_close_1', 'impl_prob_close_x', 'impl_prob_close_2',
        'overround_close',
    ]
    # Add engineered from deep_dive
    engineered = [
        'change1_x_vol1', 'change2_x_vol2', 'changex_x_volx',
        'change_ratio_1_2', 'vol_ratio_1_2', 'total_volatility',
        'impl_prob_diff_1_2', 'or_change_x_vol', 'odds_range_total',
    ]
    all_feats = base_features + engineered + new_features
    all_feats = list(dict.fromkeys(all_feats))  # deduplicate keeping order
    all_feats = [c for c in all_feats if c in df_enhanced.columns]

    df = df_enhanced[df_enhanced['actual_outcome'].notna()].copy()
    df = df.sort_values('match_date').reset_index(drop=True)

    # Create missing engineered features
    for col in engineered:
        if col not in df.columns:
            if col == 'change1_x_vol1' and 'change_pct_1' in df.columns and 'volatility_1' in df.columns:
                df[col] = df['change_pct_1'] * df['volatility_1']
            elif col == 'change2_x_vol2' and 'change_pct_2' in df.columns and 'volatility_2' in df.columns:
                df[col] = df['change_pct_2'] * df['volatility_2']
            elif col == 'changex_x_volx' and 'change_pct_x' in df.columns and 'volatility_x' in df.columns:
                df[col] = df['change_pct_x'] * df['volatility_x']
            elif col == 'change_ratio_1_2' and 'change_pct_1' in df.columns and 'change_pct_2' in df.columns:
                df[col] = np.where(df['change_pct_2'] != 0, df['change_pct_1'] / df['change_pct_2'].replace(0, 0.001), 0)
            elif col == 'vol_ratio_1_2' and 'volatility_1' in df.columns and 'volatility_2' in df.columns:
                df[col] = np.where(df['volatility_2'] != 0, df['volatility_1'] / df['volatility_2'].replace(0, 0.001), 0)
            elif col == 'total_volatility':
                df[col] = df.get('volatility_1', pd.Series(0, index=df.index)).fillna(0) + \
                          df.get('volatility_x', pd.Series(0, index=df.index)).fillna(0) + \
                          df.get('volatility_2', pd.Series(0, index=df.index)).fillna(0)
            elif col == 'impl_prob_diff_1_2' and 'impl_prob_close_1' in df.columns and 'impl_prob_close_2' in df.columns:
                df[col] = df['impl_prob_close_1'] - df['impl_prob_close_2']
            elif col == 'or_change_x_vol' and 'overround_change' in df.columns:
                df['overround_change'] = df['overround_change'].fillna(0)
                df[col] = df['overround_change'] * (df.get('volatility_1', pd.Series(0, index=df.index)).fillna(0) +
                                                     df.get('volatility_2', pd.Series(0, index=df.index)).fillna(0))
            elif col == 'odds_range_total':
                df[col] = (df.get('odds_range_1', pd.Series(0, index=df.index)).fillna(0) +
                           df.get('odds_range_x', pd.Series(0, index=df.index)).fillna(0) +
                           df.get('odds_range_2', pd.Series(0, index=df.index)).fillna(0))

    all_feats = [c for c in all_feats if c in df.columns]
    P(f"  Ukupno feature-ova za ensemble: {len(all_feats)}")
    R(f"Ensemble features: {len(all_feats)}")

    # Encode target
    le = LabelEncoder()
    df['target'] = le.fit_transform(df['actual_outcome'])

    # Fill nan / inf
    X = df[all_feats].replace([np.inf, -np.inf], np.nan).fillna(0).values
    y = df['target'].values

    # Time-based split
    split_idx = int(len(df) * 0.8)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    P(f"  Train: {len(X_train)}, Test: {len(X_test)}")
    R(f"Train: {len(X_train)}, Test: {len(X_test)}")

    # ── Individual models ──
    subheader("5.1 Individual Models")
    R("\n--- 5.1 Individual Models ---")

    models = {}
    # 1. GBM
    gbm = GradientBoostingClassifier(n_estimators=150, max_depth=3, learning_rate=0.05,
                                     subsample=0.8, min_samples_leaf=10, random_state=42)
    gbm.fit(X_train, y_train)
    models['GBM'] = gbm
    P(f"  GBM: train={gbm.score(X_train, y_train)*100:.1f}%, test={gbm.score(X_test, y_test)*100:.1f}%")
    R(f"GBM: test={gbm.score(X_test, y_test)*100:.1f}%")

    # 2. Logistic Regression
    lr = LogisticRegression(max_iter=1000, C=0.1, random_state=42)
    lr.fit(X_train, y_train)
    models['LR'] = lr
    P(f"  LR:  train={lr.score(X_train, y_train)*100:.1f}%, test={lr.score(X_test, y_test)*100:.1f}%")
    R(f"LR: test={lr.score(X_test, y_test)*100:.1f}%")

    # 3. Random Forest
    rf = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42, n_jobs=1)
    rf.fit(X_train, y_train)
    models['RF'] = rf
    P(f"  RF:  train={rf.score(X_train, y_train)*100:.1f}%, test={rf.score(X_test, y_test)*100:.1f}%")
    R(f"RF: test={rf.score(X_test, y_test)*100:.1f}%")

    # 4. XGBoost (or fallback to extra GBM with different params)
    try:
        from xgboost import XGBClassifier
        xgb = XGBClassifier(n_estimators=150, max_depth=3, learning_rate=0.05,
                            subsample=0.8, use_label_encoder=False, eval_metric='mlogloss',
                            random_state=42, n_jobs=1, verbosity=0)
        xgb.fit(X_train, y_train)
        models['XGB'] = xgb
        P(f"  XGB: train={xgb.score(X_train, y_train)*100:.1f}%, test={xgb.score(X_test, y_test)*100:.1f}%")
        R(f"XGB: test={xgb.score(X_test, y_test)*100:.1f}%")
    except ImportError:
        P("  [INFO] xgboost nije instaliran, koristim Extra GBM")
        R("XGBoost not available, using extra GBM")
        xgb2 = GradientBoostingClassifier(n_estimators=200, max_depth=4, learning_rate=0.03,
                                          subsample=0.7, random_state=99)
        xgb2.fit(X_train, y_train)
        models['GBM2'] = xgb2
        P(f"  GBM2: train={xgb2.score(X_train, y_train)*100:.1f}%, test={xgb2.score(X_test, y_test)*100:.1f}%")
        R(f"GBM2: test={xgb2.score(X_test, y_test)*100:.1f}%")

    # 5. SHARP rule-based "model" probabilities
    # Encodes SHARP signal as probability boost
    sharp_proba_train = np.full((len(X_train), len(le.classes_)), 1/3)
    sharp_proba_test = np.full((len(X_test), len(le.classes_)), 1/3)
    df_train = df.iloc[:split_idx].copy()
    df_test_part = df.iloc[split_idx:].copy()
    for i, (_, row) in enumerate(df_train.iterrows()):
        pred = get_predicted_outcome(row)
        if pred and row.get('classification', '') in ('SHARP_MONEY', 'STEAM_MOVE'):
            try:
                idx = list(le.classes_).index(pred)
                sharp_proba_train[i, idx] = 0.55
                for j in range(len(le.classes_)):
                    if j != idx:
                        sharp_proba_train[i, j] = 0.45 / (len(le.classes_) - 1)
            except ValueError:
                pass
    for i, (_, row) in enumerate(df_test_part.iterrows()):
        pred = get_predicted_outcome(row)
        if pred and row.get('classification', '') in ('SHARP_MONEY', 'STEAM_MOVE'):
            try:
                idx = list(le.classes_).index(pred)
                sharp_proba_test[i, idx] = 0.55
                for j in range(len(le.classes_)):
                    if j != idx:
                        sharp_proba_test[i, j] = 0.45 / (len(le.classes_) - 1)
            except ValueError:
                pass

    # ── Ensemble Methods ──
    subheader("5.2 Ensemble Methods")
    R("\n--- 5.2 Ensemble Methods ---")

    ensemble_results = []

    # a) Soft Voting
    model_keys = list(models.keys())
    all_probas_test = []
    all_probas_train = []
    for key in model_keys:
        all_probas_test.append(models[key].predict_proba(X_test))
        all_probas_train.append(models[key].predict_proba(X_train))
    all_probas_test.append(sharp_proba_test)
    all_probas_train.append(sharp_proba_train)

    avg_proba_test = np.mean(all_probas_test, axis=0)
    soft_preds = avg_proba_test.argmax(axis=1)
    soft_acc = accuracy_score(y_test, soft_preds) * 100
    P(f"  Soft Voting: test={soft_acc:.1f}%")
    R(f"Soft Voting: test={soft_acc:.1f}%")
    ensemble_results.append(('Soft Voting', soft_acc))

    # b) Weighted Voting (weights = train accuracy)
    weights = []
    for key in model_keys:
        w = models[key].score(X_train, y_train)
        weights.append(w)
    # SHARP rule-based weight
    sharp_train_preds = sharp_proba_train.argmax(axis=1)
    sharp_train_acc = accuracy_score(y_train, sharp_train_preds)
    weights.append(sharp_train_acc)

    w_sum = sum(weights)
    weights_norm = [w / w_sum for w in weights]
    weighted_proba = sum(w * p for w, p in zip(weights_norm, all_probas_test))
    weighted_preds = weighted_proba.argmax(axis=1)
    weighted_acc = accuracy_score(y_test, weighted_preds) * 100
    P(f"  Weighted Voting: test={weighted_acc:.1f}% (weights: {[f'{k}={w:.3f}' for k, w in zip(model_keys + ['SHARP'], weights_norm)]})")
    R(f"Weighted Voting: test={weighted_acc:.1f}%")
    ensemble_results.append(('Weighted Voting', weighted_acc))

    # c) Stacking (meta-learner on model outputs)
    subheader("5.3 Stacking Ensemble")
    R("\n--- 5.3 Stacking ---")
    # Create meta-features: each model's class probabilities
    meta_train = np.hstack(all_probas_train)
    meta_test = np.hstack(all_probas_test)

    meta_lr = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
    meta_lr.fit(meta_train, y_train)
    stack_preds = meta_lr.predict(meta_test)
    stack_acc = accuracy_score(y_test, stack_preds) * 100
    P(f"  Stacking (LR meta): test={stack_acc:.1f}%")
    R(f"Stacking: test={stack_acc:.1f}%")
    ensemble_results.append(('Stacking', stack_acc))

    # d) Agreement Filter (only bet when >= 3 of N models agree)
    subheader("5.4 Agreement Filter")
    R("\n--- 5.4 Agreement Filter ---")
    individual_preds = []
    for key in model_keys:
        individual_preds.append(models[key].predict(X_test))
    individual_preds.append(sharp_proba_test.argmax(axis=1))

    n_models = len(individual_preds)
    pred_matrix = np.array(individual_preds).T  # (n_test, n_models)

    agreement_results = []
    for min_agree in [3, 4, n_models]:
        if min_agree > n_models:
            continue
        mask = []
        majority_preds = []
        for i in range(len(y_test)):
            counts = Counter(pred_matrix[i])
            most_common_val, most_common_cnt = counts.most_common(1)[0]
            if most_common_cnt >= min_agree:
                mask.append(True)
                majority_preds.append(most_common_val)
            else:
                mask.append(False)
                majority_preds.append(-1)

        mask = np.array(mask)
        if mask.sum() > 0:
            filt_preds = np.array(majority_preds)[mask]
            filt_actual = y_test[mask]
            filt_acc = accuracy_score(filt_actual, filt_preds) * 100
            P(f"  Agreement >= {min_agree}/{n_models}: {mask.sum()} bets, acc={filt_acc:.1f}%")
            R(f"Agreement >= {min_agree}: {mask.sum()} bets, acc={filt_acc:.1f}%")
            agreement_results.append((min_agree, mask.sum(), filt_acc))
        else:
            P(f"  Agreement >= {min_agree}/{n_models}: 0 bets")
            R(f"Agreement >= {min_agree}: 0 bets")

    # ── Walk-Forward Ensemble ──
    subheader("5.5 Walk-Forward Ensemble Validation")
    R("\n--- 5.5 Walk-Forward Ensemble ---")
    df['week'] = df['match_date'].dt.isocalendar().week.astype(int)
    weeks = sorted(df['week'].unique())

    wf_results = []
    for i in range(2, len(weeks)):
        train_weeks = weeks[:i]
        test_week = weeks[i]
        tr = df[df['week'].isin(train_weeks)]
        te = df[df['week'] == test_week]
        if len(tr) < 100 or len(te) < 10:
            continue

        X_tr = tr[all_feats].replace([np.inf, -np.inf], np.nan).fillna(0).values
        y_tr = tr['target'].values
        X_te = te[all_feats].replace([np.inf, -np.inf], np.nan).fillna(0).values
        y_te = te['target'].values

        try:
            g = GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=0.1,
                                           subsample=0.8, random_state=42)
            g.fit(X_tr, y_tr)
            l = LogisticRegression(max_iter=500, random_state=42)
            l.fit(X_tr, y_tr)
            r = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42, n_jobs=1)
            r.fit(X_tr, y_tr)

            # Soft voting
            p1 = g.predict_proba(X_te)
            p2 = l.predict_proba(X_te)
            p3 = r.predict_proba(X_te)
            avg = (p1 + p2 + p3) / 3
            preds = avg.argmax(axis=1)
            acc = accuracy_score(y_te, preds) * 100

            # Individual GBM for comparison
            gbm_acc = g.score(X_te, y_te) * 100

            wf_results.append({'week': test_week, 'n_test': len(te),
                               'ensemble_acc': acc, 'gbm_acc': gbm_acc})
            P(f"  Week {test_week}: n={len(te)}, Ensemble={acc:.1f}%, GBM={gbm_acc:.1f}%")
        except Exception as e:
            P(f"  Week {test_week}: error — {e}")

    if wf_results:
        wf_df = pd.DataFrame(wf_results)
        avg_ens = wf_df['ensemble_acc'].mean()
        avg_gbm = wf_df['gbm_acc'].mean()
        P(f"\n  Walk-Forward prosjek: Ensemble={avg_ens:.1f}%, GBM solo={avg_gbm:.1f}%")
        R(f"\nWalk-Forward: Ensemble={avg_ens:.1f}%, GBM={avg_gbm:.1f}%")

        # Save results
        wf_df.to_csv(os.path.join(DATA_OUT_DIR, 'ensemble_walkforward.csv'), index=False)
        P("  ensemble_walkforward.csv saved")

    # ── Summary comparison ──
    subheader("5.6 Model Comparison Summary")
    R("\n--- 5.6 Summary ---")
    P(f"  {'Model':<25} {'Test Acc':>10}")
    R(f"{'Model':<25} {'Test Acc':>10}")
    P(f"  {'-'*35}")
    for key in model_keys:
        acc = models[key].score(X_test, y_test) * 100
        P(f"  {key:<25} {acc:>9.1f}%")
        R(f"{key:<25} {acc:>9.1f}%")
    for name, acc in ensemble_results:
        P(f"  {name:<25} {acc:>9.1f}%")
        R(f"{name:<25} {acc:>9.1f}%")
    for min_a, n_bets, acc in agreement_results:
        P(f"  {'Agreement>=' + str(min_a):<25} {acc:>9.1f}% (N={n_bets})")
        R(f"{'Agreement>=' + str(min_a):<25} {acc:>9.1f}% (N={n_bets})")

    # Plot
    try:
        fig, ax = plt.subplots(figsize=(12, 6))
        all_names = model_keys + [n for n, _ in ensemble_results]
        all_accs = [models[k].score(X_test, y_test) * 100 for k in model_keys] + [a for _, a in ensemble_results]
        bars = ax.bar(all_names, all_accs, color=sns.color_palette('husl', len(all_names)))
        ax.axhline(y=33.3, color='red', linestyle='--', alpha=0.7, label='Random (33.3%)')
        ax.set_ylabel('Test Accuracy (%)')
        ax.set_title('Model & Ensemble Comparison')
        ax.legend()
        for bar, acc in zip(bars, all_accs):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, f'{acc:.1f}%',
                    ha='center', va='bottom', fontsize=9)
        plt.tight_layout()
        plt.savefig(os.path.join(PLOTS_DIR, 'ensemble_comparison.png'), dpi=DPI)
        plt.close()
        P("  [PLOT] ensemble_comparison.png saved")
    except Exception as e:
        P(f"  [WARN] Ensemble plot failed: {e}")

    P("  Module 5 complete.\n")
    return models, all_feats, le


# =============================================================================
# MODULE 6: RISK MANAGEMENT
# =============================================================================
def risk_management(match_df, finished):
    header("MODULE 6: RISK MANAGEMENT")
    R("\n" + "=" * 70)
    R("MODULE 6: RISK MANAGEMENT")
    R("=" * 70)

    # Gather stats from SHARP backtesting
    sharp = finished[finished['classification'] == 'SHARP_MONEY'].copy()
    if 'predicted' not in sharp.columns:
        sharp['predicted'] = sharp.apply(get_predicted_outcome, axis=1)
    sharp_pred = sharp[sharp['predicted'].notna()].copy()

    def _get_odds(row):
        p = row.get('predicted', '')
        if p == '1': return row.get('close_1', np.nan)
        elif p == 'X': return row.get('close_x', np.nan)
        elif p == '2': return row.get('close_2', np.nan)
        return np.nan

    sharp_pred['pred_odds'] = sharp_pred.apply(_get_odds, axis=1)
    sharp_pred['pred_odds'] = pd.to_numeric(sharp_pred['pred_odds'], errors='coerce')
    sharp_pred['correct'] = sharp_pred['predicted'] == sharp_pred['actual_outcome']
    valid = sharp_pred[sharp_pred['pred_odds'].notna() & (sharp_pred['pred_odds'] > 1)].copy()

    if len(valid) == 0:
        P("  NEDOVOLJNO PODATAKA za risk analizu")
        R("Nedovoljno podataka")
        P("  Module 6 skipped.\n")
        return

    win_rate = valid['correct'].mean()
    avg_odds = valid['pred_odds'].mean()
    med_odds = valid['pred_odds'].median()

    P(f"  SHARP betting podaci: N={len(valid)}, WR={win_rate*100:.1f}%, Avg odds={avg_odds:.2f}")
    R(f"SHARP: N={len(valid)}, WR={win_rate*100:.1f}%, Avg odds={avg_odds:.2f}")

    # ── 6.1 Position Sizing ──
    subheader("6.1 Position Sizing (Kelly Criterion)")
    R("\n--- 6.1 Kelly Criterion ---")

    b = avg_odds - 1
    p = win_rate
    q = 1 - p
    full_kelly = (b * p - q) / b if b > 0 else 0
    half_kelly = full_kelly / 2
    quarter_kelly = full_kelly / 4
    fixed_frac = 0.02

    P(f"  Win probability (p): {p:.3f}")
    P(f"  Average odds: {avg_odds:.2f} (b = {b:.2f})")
    P(f"  Full Kelly:    {full_kelly*100:.2f}% of bankroll")
    P(f"  Half Kelly:    {half_kelly*100:.2f}% (preporučeno)")
    P(f"  Quarter Kelly: {quarter_kelly*100:.2f}% (konzervativno)")
    P(f"  Fixed 2%:      {fixed_frac*100:.2f}%")
    R(f"Full Kelly: {full_kelly*100:.2f}%")
    R(f"Half Kelly: {half_kelly*100:.2f}%")
    R(f"Quarter Kelly: {quarter_kelly*100:.2f}%")

    if full_kelly <= 0:
        P("  ⚠ UPOZORENJE: Kelly <= 0 — nema matematičke prednosti za okladu!")
        R("⚠ Kelly <= 0 — nema edge-a!")

    # ── 6.2 Drawdown Protection Rules ──
    subheader("6.2 Drawdown Protection Rules")
    R("\n--- 6.2 Drawdown Protection ---")
    rules = [
        "Pravilo 1: Ako drawdown > 15% → smanji na Quarter Kelly",
        "Pravilo 2: Ako drawdown > 25% → STOP, pauziraj 48h, re-evaluiraj model",
        "Pravilo 3: Ako losing streak > 8 uzastopnih → pauziraj 48h",
        "Pravilo 4: Nikad > 10% bankrolla na jednu okladu",
        "Pravilo 5: Dnevni limit: max 5 oklada",
    ]
    for rule in rules:
        P(f"  {rule}")
        R(rule)

    # ── 6.3 Monte Carlo Simulation ──
    subheader("6.3 Monte Carlo Bankroll Simulation")
    R("\n--- 6.3 Monte Carlo ---")

    np.random.seed(42)
    n_sims = 10000
    n_bets = 500
    starting_bankroll = 1000.0

    odds_arr = valid['pred_odds'].values
    if len(odds_arr) < 10:
        odds_arr = np.array([avg_odds] * 100)

    sizing_methods = {
        'Half Kelly': half_kelly,
        'Quarter Kelly': quarter_kelly,
        'Fixed 2%': fixed_frac,
    }

    mc_summary = {}

    for method_name, frac in sizing_methods.items():
        if frac <= 0:
            P(f"  {method_name}: Kelly <= 0, skipping simulation")
            mc_summary[method_name] = {'median': starting_bankroll, 'p5': 0, 'p_ruin': 1.0, 'p_double': 0}
            continue

        final_bankrolls = np.zeros(n_sims)
        ruin_count = 0
        double_count = 0
        max_dd_all = np.zeros(n_sims)

        for sim in range(n_sims):
            bankroll = starting_bankroll
            peak = starting_bankroll
            max_dd = 0
            ruined = False
            for bet in range(n_bets):
                if bankroll < 1:
                    ruined = True
                    ruin_count += 1
                    bankroll = 0
                    max_dd = 100
                    break
                stake_frac = frac
                # Drawdown protection
                dd_pct = (peak - bankroll) / peak * 100 if peak > 0 else 0
                if dd_pct > 25:
                    # Stop betting but keep bankroll
                    break
                elif dd_pct > 15:
                    stake_frac = quarter_kelly if quarter_kelly > 0 else frac / 4

                stake = bankroll * max(0, min(stake_frac, 0.10))
                odds = np.random.choice(odds_arr)
                win = np.random.random() < win_rate
                if win:
                    bankroll += stake * (odds - 1)
                else:
                    bankroll -= stake
                peak = max(peak, bankroll)
                dd = (peak - bankroll) / peak * 100 if peak > 0 else 0
                max_dd = max(max_dd, dd)

            final_bankrolls[sim] = bankroll
            max_dd_all[sim] = max_dd
            if not ruined and bankroll >= starting_bankroll * 2:
                double_count += 1

        p_ruin = ruin_count / n_sims
        p_double = double_count / n_sims
        median_br = np.median(final_bankrolls)
        p5_br = np.percentile(final_bankrolls, 5)
        p95_br = np.percentile(final_bankrolls, 95)
        mean_dd = np.mean(max_dd_all[max_dd_all > 0]) if (max_dd_all > 0).any() else 0

        mc_summary[method_name] = {
            'median': median_br,
            'p5': p5_br,
            'p95': p95_br,
            'p_ruin': p_ruin,
            'p_double': p_double,
            'mean_max_dd': mean_dd,
        }

        P(f"\n  {method_name} ({frac*100:.2f}% per bet):")
        P(f"    Starting bankroll: {starting_bankroll:,.0f}€")
        P(f"    After {n_bets} bets:")
        P(f"      Median bankroll: {median_br:,.0f}€")
        P(f"      5th percentile:  {p5_br:,.0f}€")
        P(f"      95th percentile: {p95_br:,.0f}€")
        P(f"      Probability of ruin: {p_ruin*100:.1f}%")
        P(f"      Probability of doubling: {p_double*100:.1f}%")
        P(f"      Mean max drawdown: {mean_dd:.1f}%")
        R(f"\n{method_name}: median={median_br:,.0f}€, P(ruin)={p_ruin*100:.1f}%, P(double)={p_double*100:.1f}%")

    # Optimal starting bankroll for 1% ruin
    subheader("6.4 Optimalni Startni Bankroll")
    R("\n--- 6.4 Optimalni bankroll ---")
    # Simple heuristic: if ruin is tied to DD, need enough to survive longest losing streak
    # Expected max losing streak in 500 bets at win_rate
    expected_max_streak = -math.log(n_bets) / math.log(1 - win_rate) if win_rate < 1 else 1
    # With half kelly, each loss costs ~half_kelly * bankroll
    # After k consecutive losses: bankroll * (1 - half_kelly)^k
    # For ruin <1%, we need bankroll that survives the streak
    if half_kelly > 0:
        survival = (1 - min(half_kelly, 0.10)) ** expected_max_streak
        needed_multiplier = 1 / survival if survival > 0 else float('inf')
        optimal_start = starting_bankroll * needed_multiplier
        P(f"  Expected max losing streak (~{expected_max_streak:.0f} uzastopnih gubitaka)")
        P(f"  Za <1% ruin s Half Kelly: preporučeni startni bankroll = {optimal_start:,.0f}€")
        P(f"  Ili koristiti Quarter Kelly s {starting_bankroll:,.0f}€ startnim bankrollom")
        R(f"Expected max streak: ~{expected_max_streak:.0f}")
        R(f"Preporučeni bankroll: {optimal_start:,.0f}€")
    else:
        P("  Kelly <= 0, no positive expectation")

    # Plot MC distribution
    try:
        fig, axes = plt.subplots(1, len(sizing_methods), figsize=(18, 6))
        if len(sizing_methods) == 1:
            axes = [axes]
        for ax, (name, data) in zip(axes, mc_summary.items()):
            if data.get('p_ruin', 1) >= 0.99:
                ax.set_title(f'{name}\n(no edge)')
                continue
            # Re-run a small sim for plotting
            hist_br = []
            for _ in range(2000):
                br = starting_bankroll
                pk = br
                for _ in range(n_bets):
                    if br < 1:
                        br = 0
                        break
                    dd = (pk - br) / pk * 100 if pk > 0 else 0
                    f = sizing_methods[name] if dd <= 15 else (sizing_methods[name] / 4)
                    s = br * max(0, min(f, 0.10))
                    o = np.random.choice(odds_arr)
                    if np.random.random() < win_rate:
                        br += s * (o - 1)
                    else:
                        br -= s
                    pk = max(pk, br)
                hist_br.append(br)
            ax.hist(hist_br, bins=50, color='steelblue', edgecolor='white', alpha=0.8)
            ax.axvline(x=starting_bankroll, color='red', linestyle='--', label='Start')
            ax.axvline(x=np.median(hist_br), color='green', linestyle='-', label=f'Median={np.median(hist_br):.0f}')
            ax.set_title(f'{name}\nP(ruin)={data["p_ruin"]*100:.1f}%')
            ax.set_xlabel('Final Bankroll (€)')
            ax.legend(fontsize=8)
        plt.suptitle(f'Monte Carlo Simulation — {n_bets} bets, {n_sims:,} iterations')
        plt.tight_layout()
        plt.savefig(os.path.join(PLOTS_DIR, 'monte_carlo_bankroll.png'), dpi=DPI)
        plt.close()
        P("  [PLOT] monte_carlo_bankroll.png saved")
    except Exception as e:
        P(f"  [WARN] MC plot failed: {e}")

    P("  Module 6 complete.\n")
    return mc_summary


# =============================================================================
# MODULE 7: CONTINUOUS MONITORING & DRIFT DETECTION
# =============================================================================
def monitoring_and_drift(match_df, finished):
    header("MODULE 7: MONITORING & DRIFT DETECTION")
    R("\n" + "=" * 70)
    R("MODULE 7: MONITORING & DRIFT DETECTION")
    R("=" * 70)

    # Prepare rolling data
    fin = finished.copy()
    fin = fin.sort_values('match_date').reset_index(drop=True)
    if 'predicted' not in fin.columns:
        fin['predicted'] = fin.apply(get_predicted_outcome, axis=1)
    fin['correct'] = (fin['predicted'] == fin['actual_outcome']).astype(int)

    # ── 7.1 Rolling Accuracy ──
    subheader("7.1 Rolling Accuracy (50-bet window)")
    R("\n--- 7.1 Rolling Accuracy ---")

    window = 50
    pred_fin = fin[fin['predicted'].notna()].copy().reset_index(drop=True)
    if len(pred_fin) >= window:
        pred_fin['rolling_acc'] = pred_fin['correct'].rolling(window, min_periods=window).mean() * 100
        latest_acc = pred_fin['rolling_acc'].iloc[-1]
        min_acc = pred_fin['rolling_acc'].min()
        max_acc = pred_fin['rolling_acc'].max()
        P(f"  Latest rolling {window}-bet accuracy: {latest_acc:.1f}%")
        P(f"  Range: {min_acc:.1f}% — {max_acc:.1f}%")
        R(f"Rolling {window}: latest={latest_acc:.1f}%, range=[{min_acc:.1f}%, {max_acc:.1f}%]")

        threshold = 33.3 + 5  # need at least 5pp above random
        below_thresh = pred_fin[pred_fin['rolling_acc'] < threshold]
        if len(below_thresh) > 0:
            pct_below = len(below_thresh) / len(pred_fin[pred_fin['rolling_acc'].notna()]) * 100
            P(f"  ⚠ Periodi ispod {threshold:.0f}% threshold: {pct_below:.1f}% vremena")
            R(f"⚠ Below threshold {pct_below:.1f}% of time")
        else:
            P(f"  ✓ Nikad nije pao ispod {threshold:.0f}%")
            R(f"✓ Never below threshold")

        # Plot
        try:
            fig, ax = plt.subplots(figsize=FIGSIZE)
            ax.plot(pred_fin.index, pred_fin['rolling_acc'], 'b-', linewidth=1.5, label=f'Rolling {window} Accuracy')
            ax.axhline(y=33.3, color='red', linestyle='--', alpha=0.7, label='Random (33.3%)')
            ax.axhline(y=threshold, color='orange', linestyle='--', alpha=0.7, label=f'Threshold ({threshold:.0f}%)')
            ax.fill_between(pred_fin.index, 0, pred_fin['rolling_acc'],
                           where=pred_fin['rolling_acc'] < threshold, color='red', alpha=0.1)
            ax.set_xlabel('Bet #')
            ax.set_ylabel('Accuracy (%)')
            ax.set_title(f'Rolling {window}-Bet Accuracy')
            ax.legend()
            plt.tight_layout()
            plt.savefig(os.path.join(PLOTS_DIR, 'rolling_accuracy.png'), dpi=DPI)
            plt.close()
            P("  [PLOT] rolling_accuracy.png saved")
        except Exception as e:
            P(f"  [WARN] Rolling acc plot failed: {e}")
    else:
        P(f"  Nedovoljno podataka za {window}-bet rolling (imamo {len(pred_fin)})")
        R(f"Nedovoljno za rolling: {len(pred_fin)}")

    # ── 7.2 Feature Drift (KS test) ──
    subheader("7.2 Feature Drift — Kolmogorov-Smirnov Test")
    R("\n--- 7.2 Feature Drift ---")

    feature_cols = ['change_pct_1', 'change_pct_x', 'change_pct_2',
                    'volatility_1', 'volatility_x', 'volatility_2',
                    'overround_close']
    feature_cols = [c for c in feature_cols if c in fin.columns]

    # Split first 50% vs last 50%
    mid_idx = len(fin) // 2
    first_half = fin.iloc[:mid_idx]
    second_half = fin.iloc[mid_idx:]

    drift_results = []
    P(f"  Comparing first {len(first_half)} vs last {len(second_half)} matches:")
    R(f"\nFirst {len(first_half)} vs last {len(second_half)} matches:")

    for col in feature_cols:
        vals1 = pd.to_numeric(first_half[col], errors='coerce').dropna().values
        vals2 = pd.to_numeric(second_half[col], errors='coerce').dropna().values
        if len(vals1) < 10 or len(vals2) < 10:
            continue
        ks_stat, ks_pval = sp_stats.ks_2samp(vals1, vals2)
        drift = "DRIFT!" if ks_pval < 0.01 else "OK"
        drift_results.append({
            'feature': col,
            'ks_stat': ks_stat,
            'p_value': ks_pval,
            'drift': drift,
            'mean_1': np.mean(vals1),
            'mean_2': np.mean(vals2),
        })
        line = f"    {col:<25}: KS={ks_stat:.4f}, p={ks_pval:.4f} → {drift}"
        P(line); R(line)

    drifting = [d for d in drift_results if d['drift'] == 'DRIFT!']
    if drifting:
        P(f"\n  ⚠ {len(drifting)} features s drift-om: {[d['feature'] for d in drifting]}")
        R(f"⚠ Features s drift-om: {[d['feature'] for d in drifting]}")
    else:
        P(f"  ✓ Nema značajnog feature drift-a")
        R(f"✓ No significant drift")

    # ── 7.3 Odds Distribution Shift ──
    subheader("7.3 Odds Distribution Shift")
    R("\n--- 7.3 Odds Shift ---")
    for col in ['close_1', 'close_x', 'close_2']:
        if col in fin.columns:
            v1 = pd.to_numeric(first_half[col], errors='coerce').dropna()
            v2 = pd.to_numeric(second_half[col], errors='coerce').dropna()
            if len(v1) > 10 and len(v2) > 10:
                ks, pv = sp_stats.ks_2samp(v1, v2)
                shift = "SHIFT!" if pv < 0.01 else "OK"
                line = f"    {col}: mean {v1.mean():.2f} → {v2.mean():.2f}, KS={ks:.4f}, p={pv:.4f} → {shift}"
                P(line); R(line)

    # ── 7.4 SHARP Detection Rate ──
    subheader("7.4 SHARP Detection Rate Over Time")
    R("\n--- 7.4 SHARP Rate ---")
    if 'match_date' in fin.columns:
        daily = fin.groupby(fin['match_date'].dt.date).agg(
            total=('match_id', 'count'),
            sharp=('classification', lambda x: (x == 'SHARP_MONEY').sum()),
        )
        daily['sharp_pct'] = daily['sharp'] / daily['total'] * 100
        P(f"  SHARP detection rate by day:")
        R(f"\nSHARP rate by day:")
        for d, row in daily.iterrows():
            line = f"    {d}: {row['sharp']}/{row['total']} = {row['sharp_pct']:.1f}%"
            P(line); R(line)
        avg_rate = daily['sharp_pct'].mean()
        P(f"  Average SHARP rate: {avg_rate:.2f}%")
        R(f"Average SHARP rate: {avg_rate:.2f}%")

        # Alert if rate changes significantly
        if len(daily) >= 3:
            first_rate = daily['sharp_pct'].iloc[:len(daily)//2].mean()
            last_rate = daily['sharp_pct'].iloc[len(daily)//2:].mean()
            if abs(first_rate - last_rate) > 1.0:
                P(f"  ⚠ SHARP rate changed: {first_rate:.1f}% → {last_rate:.1f}%")
                R(f"⚠ SHARP rate shift: {first_rate:.1f}% → {last_rate:.1f}%")

    # ── 7.5 Weekly Model Health Report ──
    subheader("7.5 Weekly Model Health Report")
    R("\n--- 7.5 Model Health ---")

    health = {
        'timestamp': datetime.now().isoformat(),
        'total_matches': len(match_df),
        'finished': len(finished),
        'sharp_count': len(finished[finished['classification'] == 'SHARP_MONEY']),
    }

    if len(pred_fin) >= window:
        health['rolling_accuracy'] = round(pred_fin['rolling_acc'].iloc[-1], 1)
    health['feature_drift_count'] = len(drifting)
    health['features_drifting'] = [d['feature'] for d in drifting]

    # Status
    issues = []
    if health.get('rolling_accuracy', 50) < 38:
        issues.append("Low accuracy — consider retraining")
    if health['feature_drift_count'] > 2:
        issues.append("Multiple features drifting — data distribution may have changed")
    if len(finished) < 500:
        issues.append("Small sample size — results unreliable")

    health['status'] = 'HEALTHY' if len(issues) == 0 else 'WARNING'
    health['issues'] = issues

    P(f"  Model Status: {health['status']}")
    R(f"\nModel Status: {health['status']}")
    for issue in issues:
        P(f"    ⚠ {issue}")
        R(f"  ⚠ {issue}")
    if not issues:
        P("    ✓ Sve metrike u redu")
        R("  ✓ All metrics OK")

    # Save monitoring log
    mon_path = os.path.join(DATA_OUT_DIR, 'monitoring.csv')
    mon_row = {
        'timestamp': health['timestamp'],
        'total_matches': health['total_matches'],
        'finished': health['finished'],
        'sharp_count': health['sharp_count'],
        'rolling_accuracy': health.get('rolling_accuracy', ''),
        'drift_count': health['feature_drift_count'],
        'status': health['status'],
        'issues': '; '.join(issues) if issues else '',
    }
    mon_df = pd.DataFrame([mon_row])
    if os.path.exists(mon_path):
        existing = pd.read_csv(mon_path)
        mon_df = pd.concat([existing, mon_df], ignore_index=True)
    mon_df.to_csv(mon_path, index=False)
    P(f"  Monitoring log saved: {mon_path}")
    R(f"Monitoring log: {mon_path}")

    # Save health report
    health_path = os.path.join(REPORTS_DIR, f'model_health_{datetime.now().strftime("%Y-%m-%d")}.json')
    with open(health_path, 'w', encoding='utf-8') as f:
        json.dump(health, f, indent=2, default=str)
    P(f"  Health report: {health_path}")

    P("  Module 7 complete.\n")
    return health


# =============================================================================
# MAIN
# =============================================================================
def main():
    start_time = datetime.now()
    header("VALIDATION & EXTENSION FRAMEWORK — Starting")
    R(f"Validation Framework — {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    P(f"  Started at: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")

    # Load data
    match_df = load_match_df()
    finished = get_finished(match_df)
    P(f"  Finished matches with outcome: {len(finished)}")

    master_df = load_master()

    # ── MODULE 1 ──
    stat_results = stat_validation(match_df, finished)

    # ── MODULE 2 ──
    pa_results = power_analysis(match_df, finished)

    # ── MODULE 3 ──
    signals, paper_trades = paper_trading_system(match_df, finished, master_df)

    # ── MODULE 4 ──
    df_enhanced, new_features = feature_engineering_v2(match_df, finished, master_df)

    # ── MODULE 5 ──
    models, all_feats, le = ensemble_model(df_enhanced, new_features)

    # ── MODULE 6 ──
    mc_results = risk_management(match_df, finished)

    # ── MODULE 7 ──
    health = monitoring_and_drift(match_df, finished)

    # ── Save final report ──
    report_path = os.path.join(REPORTS_DIR, 'validation_report.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(report_lines))
    P(f"\n  Full report saved: {report_path}")

    end_time = datetime.now()
    duration = end_time - start_time
    P(f"\n  Completed at: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
    P(f"  Duration: {duration}")
    P(f"  Plots in: {PLOTS_DIR}")
    P(f"  Data in: {DATA_OUT_DIR}")
    P(f"  Paper trades in: {PAPER_DIR}")
    P(f"  Reports in: {REPORTS_DIR}")


if __name__ == '__main__':
    main()
