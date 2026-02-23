#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================
DEEP DIVE ANALYSIS — Based on Initial Odds Movement Results
================================================================
Builds on odds_analysis.py output. Loads match_analysis_final.csv
and raw CSVs for deeper investigation:
  1. SHARP_MONEY deep dive
  2. GBM model improvement
  3. Refined anomaly detection
  4. Extended clustering
  5. Edge cases
  6. Strategy backtesting
  7. Executive summary
"""

import os, sys, glob, re, warnings, gc, json
from datetime import datetime, timedelta
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from scipy.spatial.distance import pdist

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns

from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.metrics import (
    silhouette_score, confusion_matrix, classification_report
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
)
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.calibration import calibration_curve
from sklearn.inspection import PartialDependenceDisplay

warnings.filterwarnings('ignore')
pd.set_option('display.max_columns', 50)
pd.set_option('display.width', 220)
pd.set_option('display.float_format', '{:.4f}'.format)

# =============================================================================
# CONFIGURATION
# =============================================================================
DATA_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(DATA_DIR, 'output_deep')
PLOTS_DIR = os.path.join(OUTPUT_DIR, 'plots')
DATA_OUT_DIR = os.path.join(OUTPUT_DIR, 'data')
REPORT_FILE = os.path.join(OUTPUT_DIR, 'deep_report.txt')

os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(DATA_OUT_DIR, exist_ok=True)

plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette('husl')
FIGSIZE = (14, 8)
DPI = 150

report_lines = []

def R(line=''):
    """Append a line to the report."""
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
# DATA LOADING (reuses the logic from odds_analysis.py)
# =============================================================================
def load_master():
    """Load all cycle CSVs into master DataFrame."""
    header("LOADING RAW DATA")
    csv_files = sorted(glob.glob(os.path.join(DATA_DIR, '*.csv')))
    csv_files = [f for f in csv_files if 'summary' not in os.path.basename(f).lower()
                 and 'log' not in os.path.basename(f).lower()
                 and 'odds_analysis' not in os.path.basename(f).lower()
                 and 'deep_dive' not in os.path.basename(f).lower()
                 and os.path.basename(f)[0].isdigit()]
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

    # Standardize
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
    # kick_off_dt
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
    """Load the match-level analysis from the first run."""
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
    """Get finished matches with valid outcome."""
    fin = match_df[match_df['status'] == 'finished'].copy()
    fin = fin[fin['score'].notna() & (fin['score'] != '') & (fin['score'] != 'nan')]
    if 'actual_outcome' not in fin.columns:
        fin['actual_outcome'] = fin['score'].apply(parse_outcome)
    if 'total_goals' not in fin.columns:
        fin['total_goals'] = fin['score'].apply(parse_goals)
    fin = fin[fin['actual_outcome'].notna()].copy()
    return fin


def get_predicted_outcome(row):
    """Predicted outcome = outcome with most negative change_pct."""
    changes = {
        '1': row.get('change_pct_1', 0) or 0,
        'X': row.get('change_pct_x', 0) or 0,
        '2': row.get('change_pct_2', 0) or 0,
    }
    min_key = min(changes, key=changes.get)
    return min_key if changes[min_key] < 0 else None


# =============================================================================
# SECTION 1: SHARP_MONEY DEEP DIVE
# =============================================================================
def sharp_money_deep_dive(match_df, master_df, finished):
    header("SECTION 1: SHARP_MONEY DEEP DIVE")
    R("="*70)
    R("SECTION 1: SHARP_MONEY DEEP DIVE")
    R("="*70)

    sharp = finished[finished['classification'] == 'SHARP_MONEY'].copy()
    P(f"  SHARP_MONEY finished matches: {len(sharp)}")
    R(f"\nTotal SHARP_MONEY finished matches: {len(sharp)}")

    if len(sharp) < 5:
        P("  Not enough SHARP matches for deep dive")
        return

    # Add predicted outcome
    sharp['predicted'] = sharp.apply(get_predicted_outcome, axis=1)
    sharp = sharp[sharp['predicted'].notna()].copy()
    sharp['correct'] = sharp['predicted'] == sharp['actual_outcome']
    sharp['max_abs_change'] = sharp[['change_pct_1','change_pct_x','change_pct_2']].abs().max(axis=1)

    # Get closing odds for predicted outcome
    def get_pred_odds(row):
        p = row['predicted']
        if p == '1': return row.get('close_1', np.nan)
        elif p == 'X': return row.get('close_x', np.nan)
        else: return row.get('close_2', np.nan)
    sharp['pred_odds'] = sharp.apply(get_pred_odds, axis=1)

    # --- 1a. By League ---
    subheader("1a. SHARP_MONEY Accuracy by League")
    R("\n--- 1a. Accuracy by League ---")
    league_stats = sharp.groupby('league').agg(
        n=('correct', 'size'),
        wins=('correct', 'sum'),
        avg_odds=('pred_odds', 'mean')
    )
    league_stats['accuracy'] = league_stats['wins'] / league_stats['n'] * 100
    league_stats = league_stats[league_stats['n'] >= 3].sort_values('accuracy', ascending=False)

    high_acc = league_stats[league_stats['accuracy'] > 55]
    low_acc = league_stats[league_stats['accuracy'] < 40]
    P(f"  Leagues with >55% accuracy ({len(high_acc)}):")
    R(f"\nLeagues with >55% accuracy ({len(high_acc)}):")
    for lg, row in high_acc.iterrows():
        line = f"    {lg:40s}: {row['accuracy']:5.1f}% ({int(row['wins'])}/{int(row['n'])}), avg odds={row['avg_odds']:.2f}"
        P(line); R(line)

    P(f"\n  Leagues with <40% accuracy ({len(low_acc)}):")
    R(f"\nLeagues with <40% accuracy ({len(low_acc)}):")
    for lg, row in low_acc.iterrows():
        line = f"    {lg:40s}: {row['accuracy']:5.1f}% ({int(row['wins'])}/{int(row['n'])}), avg odds={row['avg_odds']:.2f}"
        P(line); R(line)

    # --- 1b. By Movement Size ---
    subheader("1b. SHARP by Movement Size Bins")
    R("\n--- 1b. SHARP by Movement Size ---")
    bins = [3, 5, 8, 12, 200]
    labels = ['3-5%', '5-8%', '8-12%', '12%+']
    sharp['size_bin'] = pd.cut(sharp['max_abs_change'], bins=bins, labels=labels, include_lowest=True)

    for label in labels:
        sub = sharp[sharp['size_bin'] == label]
        if len(sub) == 0: continue
        wins = sub['correct'].sum()
        n = len(sub)
        acc = wins / n * 100
        # ROI
        staked = sub['pred_odds'].notna().sum()
        returns = sub.loc[sub['correct'] & sub['pred_odds'].notna(), 'pred_odds'].sum()
        roi = (returns - staked) / staked * 100 if staked > 0 else 0
        line = f"  {label:10s}: Acc={acc:5.1f}% ({wins}/{n}), ROI={roi:+6.2f}%, avg_odds={sub['pred_odds'].mean():.2f}"
        P(line); R(line)

    # --- 1c. By Phase (dominant phase of movement) ---
    subheader("1c. SHARP by Timing Phase")
    R("\n--- 1c. SHARP by Phase ---")
    # Determine dominant phase: where was the biggest move for each sharp match
    sharp_ids = set(sharp['match_id'])
    if len(sharp_ids) > 0:
        sub_master = master_df[master_df['match_id'].isin(sharp_ids)].copy()
        for col in ['odds_1', 'odds_x', 'odds_2']:
            sub_master[f'd_{col}'] = sub_master.groupby('match_id')[col].diff()
        sub_master['abs_delta_max'] = sub_master[['d_odds_1','d_odds_x','d_odds_2']].abs().max(axis=1)
        # Get phase of biggest single delta per match
        idx_max = sub_master.groupby('match_id')['abs_delta_max'].idxmax()
        phase_of_max = sub_master.loc[idx_max, ['match_id', 'phase']].set_index('match_id')['phase']
        sharp['dominant_phase'] = sharp['match_id'].map(phase_of_max)

        for phase in ['early', 'mid', 'late', 'pre_match']:
            sub = sharp[sharp['dominant_phase'] == phase]
            if len(sub) == 0: continue
            wins = sub['correct'].sum()
            n = len(sub)
            acc = wins / n * 100
            staked = sub['pred_odds'].notna().sum()
            returns = sub.loc[sub['correct'] & sub['pred_odds'].notna(), 'pred_odds'].sum()
            roi = (returns - staked) / staked * 100 if staked > 0 else 0
            line = f"  {phase:12s}: Acc={acc:5.1f}% ({wins}/{n}), ROI={roi:+6.2f}%"
            P(line); R(line)

    # --- 1d. By Outcome ---
    subheader("1d. SHARP Accuracy by Predicted Outcome")
    R("\n--- 1d. SHARP by Outcome ---")
    for outcome in ['1', 'X', '2']:
        sub = sharp[sharp['predicted'] == outcome]
        if len(sub) == 0: continue
        wins = sub['correct'].sum()
        n = len(sub)
        acc = wins / n * 100
        staked = sub['pred_odds'].notna().sum()
        returns = sub.loc[sub['correct'] & sub['pred_odds'].notna(), 'pred_odds'].sum()
        roi = (returns - staked) / staked * 100 if staked > 0 else 0
        line = f"  Outcome {outcome}: Acc={acc:5.1f}% ({wins}/{n}), ROI={roi:+6.2f}%, avg_odds={sub['pred_odds'].mean():.2f}"
        P(line); R(line)

    # --- 1e. Combination Filter ---
    subheader("1e. SHARP Combination Filter")
    R("\n--- 1e. Combination Filter ---")
    # SHARP + closing odds > 1.80 + move > 5% + late/pre_match phase
    combo = sharp[
        (sharp['pred_odds'] > 1.80) &
        (sharp['max_abs_change'] > 5)
    ].copy()
    if 'dominant_phase' in sharp.columns:
        combo_late = combo[combo['dominant_phase'].isin(['late', 'pre_match'])]
    else:
        combo_late = combo

    for name, sub in [('SHARP + odds>1.80 + move>5%', combo),
                       ('  + late/pre_match phase', combo_late)]:
        if len(sub) == 0:
            line = f"  {name}: No matches"
            P(line); R(line)
            continue
        wins = sub['correct'].sum()
        n = len(sub)
        acc = wins / n * 100
        staked = sub['pred_odds'].notna().sum()
        returns = sub.loc[sub['correct'] & sub['pred_odds'].notna(), 'pred_odds'].sum()
        roi = (returns - staked) / staked * 100 if staked > 0 else 0
        line = f"  {name}: Acc={acc:5.1f}% ({wins}/{n}), ROI={roi:+6.2f}%"
        P(line); R(line)

    # --- 1f. Kelly Criterion ---
    subheader("1f. Kelly Criterion for SHARP")
    R("\n--- 1f. Kelly Criterion ---")
    overall_acc = sharp['correct'].mean()
    overall_avg_odds = sharp['pred_odds'].mean()
    # Kelly: f* = (bp - q) / b  where b=odds-1, p=win_prob, q=1-p
    b = overall_avg_odds - 1
    p = overall_acc
    q = 1 - p
    kelly_frac = (b * p - q) / b if b > 0 else 0
    half_kelly = kelly_frac / 2
    line = f"  Overall SHARP win prob: {p:.3f}, avg odds: {overall_avg_odds:.2f}"
    P(line); R(line)
    line = f"  Full Kelly fraction: {kelly_frac:.4f} ({kelly_frac*100:.2f}% of bankroll)"
    P(line); R(line)
    line = f"  Half Kelly (recommended): {half_kelly:.4f} ({half_kelly*100:.2f}%)"
    P(line); R(line)

    # --- 1g. Equity Curve + Drawdown ---
    subheader("1g. SHARP Equity Curve & Drawdown")
    R("\n--- 1g. Equity Curve ---")
    sharp_sorted = sharp.sort_values('match_date').copy()
    bankroll = 1000.0
    stake_pct = max(half_kelly, 0.02)  # minimum 2% stake
    equity = [bankroll]
    dates_eq = [sharp_sorted['match_date'].min() - pd.Timedelta(days=1)]
    max_dd = 0
    peak = bankroll
    losing_streak = 0
    max_losing_streak = 0
    returns_list = []

    for _, row in sharp_sorted.iterrows():
        odds = row['pred_odds']
        if pd.isna(odds) or odds <= 1:
            continue
        stake = bankroll * stake_pct
        if row['correct']:
            profit = stake * (odds - 1)
            bankroll += profit
            losing_streak = 0
        else:
            bankroll -= stake
            losing_streak += 1
            max_losing_streak = max(max_losing_streak, losing_streak)
        equity.append(bankroll)
        dates_eq.append(row['match_date'])
        returns_list.append((bankroll / equity[-2]) - 1 if equity[-2] > 0 else 0)
        if bankroll > peak:
            peak = bankroll
        dd = (peak - bankroll) / peak * 100
        if dd > max_dd:
            max_dd = dd

    total_return = (bankroll - 1000) / 1000 * 100

    line = f"  Starting bankroll: 1000€"
    P(line); R(line)
    line = f"  Final bankroll: {bankroll:.2f}€ ({total_return:+.2f}%)"
    P(line); R(line)
    line = f"  Maximum drawdown: {max_dd:.2f}%"
    P(line); R(line)
    line = f"  Max losing streak: {max_losing_streak}"
    P(line); R(line)

    # Sharpe ratio
    if len(returns_list) > 1:
        returns_arr = np.array(returns_list)
        sharpe = returns_arr.mean() / returns_arr.std() * np.sqrt(min(len(returns_arr), 252)) if returns_arr.std() > 1e-10 else 0
        # Sortino = mean / downside_std
        downside = returns_arr[returns_arr < 0]
        sortino = returns_arr.mean() / downside.std() * np.sqrt(min(len(returns_arr), 252)) if len(downside) > 1 and downside.std() > 1e-10 else 0
        line = f"  Sharpe ratio: {sharpe:.3f}"
        P(line); R(line)
        line = f"  Sortino ratio: {sortino:.3f}"
        P(line); R(line)

    # Plot equity curve
    try:
        fig, axes = plt.subplots(2, 1, figsize=(14, 10), gridspec_kw={'height_ratios': [3, 1]})
        axes[0].plot(range(len(equity)), equity, color='green', linewidth=1.5, label='Equity')
        axes[0].axhline(1000, color='gray', linestyle='--', alpha=0.5)
        axes[0].set_title('SHARP_MONEY Equity Curve (Half Kelly)')
        axes[0].set_ylabel('Bankroll (€)')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # Drawdown subplot
        eq_arr = np.array(equity)
        peak_arr = np.maximum.accumulate(eq_arr)
        dd_arr = (peak_arr - eq_arr) / peak_arr * 100
        axes[1].fill_between(range(len(dd_arr)), dd_arr, color='red', alpha=0.4)
        axes[1].set_ylabel('Drawdown %')
        axes[1].set_xlabel('Bet #')
        axes[1].set_title('Drawdown')
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(os.path.join(PLOTS_DIR, 'sharp_equity_curve.png'), dpi=DPI)
        plt.close()
        P("  [PLOT] sharp_equity_curve.png saved")
    except Exception as e:
        P(f"  [WARN] Equity plot failed: {e}")

    # --- 1h. Consecutive sharps ---
    subheader("1h. Consecutive/Dual SHARP signals")
    R("\n--- 1h. Dual SHARP ---")
    # Check if both class_1=SHARP and class_2=SHARP (or similar dual signals)
    all_sharp = finished.copy()
    if 'class_1' in all_sharp.columns and 'class_2' in all_sharp.columns:
        dual = all_sharp[
            ((all_sharp['class_1'] == 'SHARP_MONEY') | (all_sharp['class_1'] == 'STEAM_MOVE')) &
            ((all_sharp['class_2'] == 'SHARP_MONEY') | (all_sharp['class_2'] == 'STEAM_MOVE'))
        ]
        dual['predicted'] = dual.apply(get_predicted_outcome, axis=1)
        dual = dual[dual['predicted'].notna()]
        if len(dual) > 0:
            dual['correct'] = dual['predicted'] == dual['actual_outcome']
            wins = dual['correct'].sum()
            n = len(dual)
            acc = wins / n * 100
            line = f"  Dual SHARP/STEAM on both 1&2: {n} matches, Acc={acc:.1f}%"
            P(line); R(line)
        else:
            P("  No dual SHARP/STEAM matches found")
            R("  No dual SHARP/STEAM matches found")

    P("  Section 1 complete.")


# =============================================================================
# SECTION 2: GBM MODEL IMPROVEMENT
# =============================================================================
def gbm_model_improvement(match_df, finished):
    header("SECTION 2: GBM MODEL IMPROVEMENT")
    R("\n" + "="*70)
    R("SECTION 2: GBM MODEL IMPROVEMENT")
    R("="*70)

    # Prepare features
    feature_cols_base = [
        'change_pct_1', 'change_pct_x', 'change_pct_2',
        'volatility_1', 'volatility_x', 'volatility_2',
        'n_changes_1', 'n_changes_x', 'n_changes_2',
        'n_direction_changes_1', 'n_direction_changes_x', 'n_direction_changes_2',
        'impl_prob_close_1', 'impl_prob_close_x', 'impl_prob_close_2',
        'overround_close',
    ]
    avail = [c for c in feature_cols_base if c in finished.columns]

    df = finished[finished['actual_outcome'].notna()].copy()
    df = df.sort_values('match_date').reset_index(drop=True)
    df[avail] = df[avail].fillna(0)

    # --- 2a. Feature Engineering ---
    subheader("2a. Feature Engineering")
    R("\n--- 2a. Feature Engineering ---")
    # Interactions
    df['change1_x_vol1'] = df['change_pct_1'] * df['volatility_1']
    df['change2_x_vol2'] = df['change_pct_2'] * df['volatility_2']
    df['changex_x_volx'] = df['change_pct_x'] * df['volatility_x']
    if 'overround_change' in df.columns:
        df['overround_change'] = df['overround_change'].fillna(0)
        df['or_change_x_vol'] = df['overround_change'] * (df['volatility_1'] + df['volatility_2'])

    # Ratios
    df['change_ratio_1_2'] = np.where(df['change_pct_2'] != 0, df['change_pct_1'] / df['change_pct_2'].replace(0, 0.001), 0)
    df['vol_ratio_1_2'] = np.where(df['volatility_2'] != 0, df['volatility_1'] / df['volatility_2'].replace(0, 0.001), 0)
    df['total_volatility'] = df['volatility_1'] + df['volatility_x'] + df['volatility_2']
    df['max_abs_change'] = df[['change_pct_1','change_pct_x','change_pct_2']].abs().max(axis=1)
    df['impl_prob_diff_1_2'] = df['impl_prob_close_1'] - df['impl_prob_close_2']

    # Odds-derived
    if 'open_1' in df.columns and 'close_1' in df.columns:
        df['odds_range_total'] = (
            df.get('odds_range_1', pd.Series(0, index=df.index)).fillna(0) +
            df.get('odds_range_x', pd.Series(0, index=df.index)).fillna(0) +
            df.get('odds_range_2', pd.Series(0, index=df.index)).fillna(0)
        )

    engineered_cols = [
        'change1_x_vol1', 'change2_x_vol2', 'changex_x_volx',
        'change_ratio_1_2', 'vol_ratio_1_2', 'total_volatility',
        'max_abs_change', 'impl_prob_diff_1_2',
    ]
    if 'or_change_x_vol' in df.columns:
        engineered_cols.append('or_change_x_vol')
    if 'odds_range_total' in df.columns:
        engineered_cols.append('odds_range_total')

    all_features = avail + engineered_cols
    all_features = [c for c in all_features if c in df.columns]
    P(f"  Total features: {len(all_features)}")
    R(f"Total features: {len(all_features)}")

    # Encode target
    le = LabelEncoder()
    df['target'] = le.fit_transform(df['actual_outcome'])
    class_names = le.classes_

    # Replace inf with nan then fill
    X = df[all_features].replace([np.inf, -np.inf], np.nan).fillna(0).values
    y = df['target'].values

    # Time-based split (80/20)
    split_idx = int(len(df) * 0.8)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    df_test = df.iloc[split_idx:].copy()
    P(f"  Train: {len(X_train)}, Test: {len(X_test)}")
    R(f"Train: {len(X_train)}, Test: {len(X_test)}")

    # --- 2b. Baseline models ---
    subheader("2b. Baseline Models")
    R("\n--- 2b. Baseline Models ---")

    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_train, y_train)
    lr_train = lr.score(X_train, y_train) * 100
    lr_test = lr.score(X_test, y_test) * 100
    P(f"  Logistic Regression: train={lr_train:.1f}%, test={lr_test:.1f}%")
    R(f"Logistic Regression: train={lr_train:.1f}%, test={lr_test:.1f}%")

    rf = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    rf_train = rf.score(X_train, y_train) * 100
    rf_test = rf.score(X_test, y_test) * 100
    P(f"  Random Forest: train={rf_train:.1f}%, test={rf_test:.1f}%")
    R(f"Random Forest: train={rf_train:.1f}%, test={rf_test:.1f}%")

    gbm = GradientBoostingClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.05,
        min_samples_leaf=20, subsample=0.8, random_state=42
    )
    gbm.fit(X_train, y_train)
    gbm_train = gbm.score(X_train, y_train) * 100
    gbm_test = gbm.score(X_test, y_test) * 100
    P(f"  GBM (improved): train={gbm_train:.1f}%, test={gbm_test:.1f}%")
    R(f"GBM (improved): train={gbm_train:.1f}%, test={gbm_test:.1f}%")

    # --- 2c. Hyperparameter Tuning (small grid) ---
    subheader("2c. GBM Hyperparameter Tuning")
    R("\n--- 2c. Hyperparameter Tuning ---")
    param_grid = {
        'n_estimators': [150, 300],
        'max_depth': [3, 5],
        'learning_rate': [0.05, 0.1],
        'min_samples_leaf': [10, 30],
    }
    P("  Running GridSearchCV (16 combos x 3 folds)...")
    tscv = TimeSeriesSplit(n_splits=3)
    gs = GridSearchCV(
        GradientBoostingClassifier(subsample=0.8, random_state=42),
        param_grid, cv=tscv, scoring='accuracy', n_jobs=1, verbose=0
    )
    gs.fit(X_train, y_train)
    best_gbm = gs.best_estimator_
    best_params = gs.best_params_
    best_cv = gs.best_score_ * 100
    best_test = best_gbm.score(X_test, y_test) * 100

    P(f"  Best params: {best_params}")
    P(f"  Best CV accuracy: {best_cv:.1f}%")
    P(f"  Best test accuracy: {best_test:.1f}%")
    R(f"Best params: {best_params}")
    R(f"Best CV accuracy: {best_cv:.1f}%")
    R(f"Best test accuracy: {best_test:.1f}%")

    # --- 2d. Ensemble (Voting Classifier) ---
    subheader("2d. Ensemble Voting Classifier")
    R("\n--- 2d. Ensemble ---")
    ensemble = VotingClassifier(
        estimators=[('lr', lr), ('rf', rf), ('gbm', best_gbm)],
        voting='soft'
    )
    ensemble.fit(X_train, y_train)
    ens_train = ensemble.score(X_train, y_train) * 100
    ens_test = ensemble.score(X_test, y_test) * 100
    P(f"  Ensemble: train={ens_train:.1f}%, test={ens_test:.1f}%")
    R(f"Ensemble: train={ens_train:.1f}%, test={ens_test:.1f}%")

    # --- 2e. Feature importance (Top 20) ---
    subheader("2e. Feature Importance (Best GBM)")
    R("\n--- 2e. Feature Importance ---")
    importances = best_gbm.feature_importances_
    feat_imp = pd.Series(importances, index=all_features).sort_values(ascending=False)
    top20 = feat_imp.head(20)
    for fname, imp in top20.items():
        line = f"    {fname:35s}: {imp:.4f}"
        P(line); R(line)

    try:
        fig, ax = plt.subplots(figsize=(12, 8))
        top20.plot.barh(ax=ax, color='steelblue')
        ax.set_xlabel('Importance')
        ax.set_title('Top 20 Feature Importances (Best GBM)')
        ax.invert_yaxis()
        plt.tight_layout()
        plt.savefig(os.path.join(PLOTS_DIR, 'deep_feature_importance.png'), dpi=DPI)
        plt.close()
        P("  [PLOT] deep_feature_importance.png saved")
    except Exception as e:
        P(f"  [WARN] Feature importance plot failed: {e}")

    # --- 2f. Partial Dependence Plots (top 5) ---
    subheader("2f. Partial Dependence Plots")
    R("\n--- 2f. Partial Dependence ---")
    try:
        top5_idx = [all_features.index(f) for f in top20.index[:5] if f in all_features]
        if len(top5_idx) > 0:
            fig, ax = plt.subplots(figsize=(18, 10))
            PartialDependenceDisplay.from_estimator(
                best_gbm, X_train, top5_idx,
                feature_names=all_features, ax=ax, grid_resolution=30,
                target=0
            )
            plt.suptitle('Partial Dependence — Top 5 Features')
            plt.tight_layout()
            plt.savefig(os.path.join(PLOTS_DIR, 'partial_dependence.png'), dpi=DPI)
            plt.close()
            P("  [PLOT] partial_dependence.png saved")
    except Exception as e:
        P(f"  [WARN] PDP plot failed: {e}")

    # --- 2g. Calibration (Reliability Diagram) ---
    subheader("2g. GBM Calibration")
    R("\n--- 2g. Calibration ---")
    try:
        proba_test = best_gbm.predict_proba(X_test)
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        for i, cls_name in enumerate(class_names):
            y_bin = (y_test == i).astype(int)
            prob_pos = proba_test[:, i]
            fraction_pos, mean_predicted = calibration_curve(y_bin, prob_pos, n_bins=10, strategy='uniform')
            axes[i].plot(mean_predicted, fraction_pos, 's-', label='GBM')
            axes[i].plot([0, 1], [0, 1], 'k--', label='Perfect')
            axes[i].set_title(f'Calibration: Outcome {cls_name}')
            axes[i].set_xlabel('Mean Predicted Prob')
            axes[i].set_ylabel('Fraction Positive')
            axes[i].legend()
        plt.tight_layout()
        plt.savefig(os.path.join(PLOTS_DIR, 'gbm_calibration.png'), dpi=DPI)
        plt.close()
        P("  [PLOT] gbm_calibration.png saved")
    except Exception as e:
        P(f"  [WARN] Calibration plot failed: {e}")

    # --- 2h. ROI on test set ---
    subheader("2h. ROI Simulation on Test Set")
    R("\n--- 2h. Test Set ROI ---")
    proba_test = best_gbm.predict_proba(X_test)
    df_test = df_test.copy()
    df_test['gbm_pred_idx'] = proba_test.argmax(axis=1)
    df_test['gbm_pred'] = le.inverse_transform(df_test['gbm_pred_idx'])
    df_test['gbm_max_prob'] = proba_test.max(axis=1)
    df_test['gbm_correct'] = df_test['gbm_pred'] == df_test['actual_outcome']

    def get_odds_for_pred(row, pred_col='gbm_pred'):
        p = row[pred_col]
        if p == '1': return row.get('close_1', np.nan)
        elif p == 'X': return row.get('close_x', np.nan)
        else: return row.get('close_2', np.nan)

    df_test['gbm_pred_odds'] = df_test.apply(get_odds_for_pred, axis=1)
    valid = df_test[df_test['gbm_pred_odds'].notna() & (df_test['gbm_pred_odds'] > 1)].copy()

    # Flat stake
    staked = len(valid)
    returns = valid.loc[valid['gbm_correct'], 'gbm_pred_odds'].sum()
    roi_flat = (returns - staked) / staked * 100 if staked > 0 else 0
    P(f"  GBM Flat Stake: {staked} bets, ROI={roi_flat:+.2f}%")
    R(f"GBM Flat Stake: {staked} bets, ROI={roi_flat:+.2f}%")

    # Kelly stake
    bankroll_kelly = 1000.0
    for _, row in valid.iterrows():
        odds = row['gbm_pred_odds']
        prob = row['gbm_max_prob']
        b = odds - 1
        kelly_f = (b * prob - (1 - prob)) / b if b > 0 else 0
        kelly_f = max(0, min(kelly_f / 2, 0.10))  # half kelly, cap at 10%
        stake = bankroll_kelly * kelly_f
        if row['gbm_correct']:
            bankroll_kelly += stake * (odds - 1)
        else:
            bankroll_kelly -= stake
    roi_kelly = (bankroll_kelly - 1000) / 1000 * 100
    P(f"  GBM Kelly Stake: Final bankroll={bankroll_kelly:.2f}€, ROI={roi_kelly:+.2f}%")
    R(f"GBM Kelly Stake: Final bankroll={bankroll_kelly:.2f}€, ROI={roi_kelly:+.2f}%")

    # --- 2i. Walk-Forward Validation ---
    subheader("2i. Walk-Forward Validation")
    R("\n--- 2i. Walk-Forward ---")
    # Split by week
    df['week'] = df['match_date'].dt.isocalendar().week.astype(int)
    weeks = sorted(df['week'].unique())
    wf_results = []
    for i in range(1, len(weeks)):
        train_weeks = weeks[:i]
        test_week = weeks[i]
        tr = df[df['week'].isin(train_weeks)]
        te = df[df['week'] == test_week]
        if len(tr) < 50 or len(te) < 10:
            continue
        X_tr = tr[all_features].replace([np.inf, -np.inf], np.nan).fillna(0).values
        y_tr = tr['target'].values
        X_te = te[all_features].replace([np.inf, -np.inf], np.nan).fillna(0).values
        y_te = te['target'].values
        try:
            m = GradientBoostingClassifier(n_estimators=150, max_depth=3, learning_rate=0.1, subsample=0.8, random_state=42)
            m.fit(X_tr, y_tr)
            acc = m.score(X_te, y_te) * 100
            wf_results.append({'week': test_week, 'n_test': len(te), 'accuracy': acc})
            P(f"  Week {test_week}: train={len(tr)}, test={len(te)}, acc={acc:.1f}%")
        except:
            pass

    if wf_results:
        wf_df = pd.DataFrame(wf_results)
        avg_wf = wf_df['accuracy'].mean()
        P(f"  Walk-Forward avg accuracy: {avg_wf:.1f}%")
        R(f"Walk-Forward avg accuracy: {avg_wf:.1f}%")
        R(f"Weekly breakdown: {wf_df.to_string(index=False)}")

    # --- 2j. Per-League Models (Top 10) ---
    subheader("2j. Per-League Models")
    R("\n--- 2j. Per-League Models ---")
    league_counts = df['league'].value_counts()
    top_leagues = league_counts[league_counts >= 30].head(10).index.tolist()
    for lg in top_leagues:
        lg_df = df[df['league'] == lg].copy()
        if len(lg_df) < 30:
            continue
        sp = int(len(lg_df) * 0.7)
        X_tr = lg_df[all_features].iloc[:sp].replace([np.inf, -np.inf], np.nan).fillna(0).values
        y_tr = lg_df['target'].iloc[:sp].values
        X_te = lg_df[all_features].iloc[sp:].replace([np.inf, -np.inf], np.nan).fillna(0).values
        y_te = lg_df['target'].iloc[sp:].values
        if len(set(y_tr)) < 2 or len(X_te) < 5:
            continue
        try:
            m = GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=0.1, random_state=42)
            m.fit(X_tr, y_tr)
            acc = m.score(X_te, y_te) * 100
            line = f"  {lg:40s}: test_acc={acc:.1f}% (train={len(X_tr)}, test={len(X_te)})"
            P(line); R(line)
        except:
            pass

    P("  Section 2 complete.")
    return best_gbm, all_features, le, df


# =============================================================================
# SECTION 3: REFINED ANOMALY DETECTION
# =============================================================================
def refined_anomaly_detection(match_df, finished):
    header("SECTION 3: REFINED ANOMALY DETECTION")
    R("\n" + "="*70)
    R("SECTION 3: REFINED ANOMALY DETECTION")
    R("="*70)

    df = match_df.copy()

    # --- 3a. Percentile-based threshold per league ---
    subheader("3a. League-Adjusted Z-Scores")
    R("\n--- 3a. League-Adjusted Z-Scores ---")

    # Compute per-league stats
    league_grp = df.groupby('league')
    for suffix in ['1', 'x', '2']:
        col = f'change_pct_{suffix}'
        abs_col = f'abs_change_{suffix}'
        df[abs_col] = df[col].abs()
        league_mean = league_grp[abs_col].transform('mean')
        league_std = league_grp[abs_col].transform('std').replace(0, 1)
        df[f'league_z_{suffix}'] = (df[abs_col] - league_mean) / league_std

    # Composite suspicion score v2
    df['suspicion_v2'] = 0.0

    # Z-score outliers (per-league)
    for suffix in ['1', 'x', '2']:
        z_col = f'league_z_{suffix}'
        df['suspicion_v2'] += np.where(df[z_col] > 3, 3, np.where(df[z_col] > 2, 1, 0))

    # Volatility outlier (per-league)
    for suffix in ['1', 'x', '2']:
        vol_col = f'volatility_{suffix}'
        if vol_col in df.columns:
            league_vol_mean = league_grp[vol_col].transform('mean')
            league_vol_std = league_grp[vol_col].transform('std').replace(0, 1)
            vol_z = (df[vol_col].fillna(0) - league_vol_mean) / league_vol_std
            df['suspicion_v2'] += np.where(vol_z > 3, 2, np.where(vol_z > 2, 1, 0))

    # Overround spike
    if 'overround_change' in df.columns:
        or_abs = df['overround_change'].abs().fillna(0)
        or_mean = league_grp['overround_change'].transform(lambda x: x.abs().mean())
        or_std = league_grp['overround_change'].transform(lambda x: x.abs().std()).replace(0, 1)
        or_z = (or_abs - or_mean) / or_std
        df['suspicion_v2'] += np.where(or_z > 3, 2, 0)

    # Reverse movement on favourite
    open_1 = df['open_1'].fillna(0)
    open_2 = df['open_2'].fillna(0)
    fav_home = open_1 < open_2
    ch1 = df['change_pct_1'].fillna(0)
    ch2 = df['change_pct_2'].fillna(0)
    df['suspicion_v2'] += np.where(fav_home & (ch1 > 5), 3, 0)
    df['suspicion_v2'] += np.where((~fav_home) & (ch2 > 5) & (open_2 > 0), 3, 0)

    # Cross-outcome inconsistency
    changes_abs = df[['change_pct_1','change_pct_x','change_pct_2']].abs().fillna(0)
    max_ch = changes_abs.max(axis=1)
    min_ch = changes_abs.min(axis=1)
    df['suspicion_v2'] += np.where((max_ch > 8) & (min_ch < 0.5), 2, 0)

    # Exotic league bonus (leagues with <10 matches)
    league_sizes = df['league'].map(df.groupby('league').size())
    df['suspicion_v2'] += np.where(league_sizes < 10, 1, 0)

    # Count suspicious
    susp_count = (df['suspicion_v2'] > 0).sum()
    p99 = df['suspicion_v2'].quantile(0.99)
    top_thresh = max(p99, 5)
    really_susp = df[df['suspicion_v2'] >= top_thresh]
    P(f"  Suspicion v2 > 0: {susp_count} matches")
    P(f"  99th percentile threshold: {top_thresh:.1f}")
    P(f"  Matches above 99th pctile: {len(really_susp)}")
    R(f"Suspicion v2 > 0: {susp_count}")
    R(f"99th percentile threshold: {top_thresh:.1f}")
    R(f"Truly suspicious (>=p99): {len(really_susp)}")

    # --- 3b. Top 50 ---
    subheader("3b. Top 50 Most Suspicious (Refined)")
    R("\n--- 3b. Top 50 ---")
    top50 = df.nlargest(50, 'suspicion_v2')
    top50_out = []
    for rank, (_, row) in enumerate(top50.iterrows(), 1):
        reasons = []
        for suffix in ['1', 'x', '2']:
            z = row.get(f'league_z_{suffix}', 0)
            if z > 2:
                reasons.append(f'Z_{suffix}={z:.1f}')
        if row.get('change_pct_1', 0) > 5 and row.get('open_1', 99) < row.get('open_2', 0):
            reasons.append(f'FAV_REVERSE')
        score = row['suspicion_v2']
        line = f"  #{rank:2d} Score={score:5.1f} | {row.get('home','')} vs {row.get('away','')} | {row.get('league','')} | {str(row.get('match_date',''))[:10]} | {', '.join(reasons)}"
        P(line)
        if rank <= 20:
            R(line)
        top50_out.append({
            'rank': rank, 'score': score,
            'home': row.get('home',''), 'away': row.get('away',''),
            'league': row.get('league',''), 'match_date': str(row.get('match_date',''))[:10],
            'change_pct_1': row.get('change_pct_1', 0),
            'change_pct_x': row.get('change_pct_x', 0),
            'change_pct_2': row.get('change_pct_2', 0),
        })

    pd.DataFrame(top50_out).to_csv(os.path.join(DATA_OUT_DIR, 'top50_suspicious_v2.csv'), index=False)
    P("  top50_suspicious_v2.csv saved")

    # --- 3c. Liga Hotspots ---
    subheader("3c. Liga Hotspots")
    R("\n--- 3c. Liga Hotspots ---")
    league_susp = df.groupby('league').agg(
        n_matches=('suspicion_v2', 'size'),
        n_suspicious=('suspicion_v2', lambda x: (x >= top_thresh).sum()),
        avg_score=('suspicion_v2', 'mean'),
    )
    league_susp['pct_suspicious'] = league_susp['n_suspicious'] / league_susp['n_matches'] * 100
    league_susp = league_susp[league_susp['n_matches'] >= 5].sort_values('pct_suspicious', ascending=False)
    P("  Top 15 leagues by % suspicious:")
    R("\nTop 15 leagues by % suspicious:")
    for lg, row in league_susp.head(15).iterrows():
        line = f"    {lg:40s}: {row['pct_suspicious']:5.1f}% ({int(row['n_suspicious'])}/{int(row['n_matches'])}), avg_score={row['avg_score']:.1f}"
        P(line); R(line)

    # --- 3d. Cluster overlap ---
    subheader("3d. Suspicion × Cluster Overlap")
    R("\n--- 3d. Cluster Overlap ---")
    if 'cluster' in df.columns:
        for cl in sorted(df['cluster'].dropna().unique()):
            cl_df = df[df['cluster'] == cl]
            n_susp = (cl_df['suspicion_v2'] >= top_thresh).sum()
            pct = n_susp / len(cl_df) * 100 if len(cl_df) > 0 else 0
            line = f"  Cluster {cl}: {pct:.1f}% suspicious ({n_susp}/{len(cl_df)})"
            P(line); R(line)

    P("  Section 3 complete.")
    return df


# =============================================================================
# SECTION 4: EXTENDED CLUSTERING
# =============================================================================
def extended_clustering(match_df):
    header("SECTION 4: EXTENDED CLUSTERING")
    R("\n" + "="*70)
    R("SECTION 4: EXTENDED CLUSTERING")
    R("="*70)

    cluster_features = [
        'change_pct_1', 'change_pct_x', 'change_pct_2',
        'volatility_1', 'volatility_x', 'volatility_2',
        'n_direction_changes_1', 'n_direction_changes_x', 'n_direction_changes_2',
        'overround_change',
    ]
    avail = [c for c in cluster_features if c in match_df.columns]
    df = match_df.dropna(subset=avail).copy()
    X_raw = df[avail].fillna(0).replace([np.inf, -np.inf], 0).values
    scaler = StandardScaler()
    X = scaler.fit_transform(X_raw)
    P(f"  Clustering on {len(df)} matches, {len(avail)} features")

    # --- 4a. KMeans 3-6 clusters ---
    subheader("4a. KMeans with K=3 to 6")
    R("\n--- 4a. KMeans K=3-6 ---")
    best_sil = -1
    best_k = 2
    results_k = []
    for k in range(2, 7):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X)
        sil = silhouette_score(X, labels)
        results_k.append({'k': k, 'silhouette': sil})
        line = f"  K={k}: silhouette={sil:.4f}"
        P(line); R(line)
        if sil > best_sil:
            best_sil = sil
            best_k = k

    P(f"  Best K: {best_k} (silhouette={best_sil:.4f})")
    R(f"Best K: {best_k} (silhouette={best_sil:.4f})")

    # Refit with best K
    km_best = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    df['cluster_ext'] = km_best.fit_predict(X)

    # --- 4b. Hierarchical Clustering ---
    subheader("4b. Hierarchical Clustering")
    R("\n--- 4b. Hierarchical ---")
    # Use subset for dendrogram (too large otherwise)
    sample_size = min(3000, len(X))
    idx_sample = np.random.RandomState(42).choice(len(X), sample_size, replace=False)
    X_sample = X[idx_sample]

    try:
        Z = linkage(X_sample, method='ward')
        fig, ax = plt.subplots(figsize=(16, 8))
        dendrogram(Z, truncate_mode='lastp', p=30, ax=ax,
                   leaf_rotation=90, leaf_font_size=8)
        ax.set_title('Hierarchical Clustering Dendrogram (Ward, sample=3000)')
        ax.set_ylabel('Distance')
        plt.tight_layout()
        plt.savefig(os.path.join(PLOTS_DIR, 'dendrogram.png'), dpi=DPI)
        plt.close()
        P("  [PLOT] dendrogram.png saved")

        # Cut at various levels
        for n_cl in [3, 4, 5]:
            hc_labels = fcluster(Z, n_cl, criterion='maxclust')
            sil = silhouette_score(X_sample, hc_labels)
            line = f"  Hierarchical K={n_cl}: silhouette={sil:.4f}"
            P(line); R(line)
    except Exception as e:
        P(f"  [WARN] Hierarchical clustering failed: {e}")

    # --- 4c. DBSCAN ---
    subheader("4c. DBSCAN")
    R("\n--- 4c. DBSCAN ---")
    try:
        dbscan = DBSCAN(eps=2.0, min_samples=20)
        db_labels = dbscan.fit_predict(X)
        n_clusters_db = len(set(db_labels)) - (1 if -1 in db_labels else 0)
        n_noise = (db_labels == -1).sum()
        P(f"  DBSCAN clusters: {n_clusters_db}, noise points: {n_noise} ({n_noise/len(db_labels)*100:.1f}%)")
        R(f"DBSCAN clusters: {n_clusters_db}, noise points: {n_noise}")
        if n_clusters_db >= 2:
            valid_mask = db_labels != -1
            sil = silhouette_score(X[valid_mask], db_labels[valid_mask])
            P(f"  DBSCAN silhouette (excl noise): {sil:.4f}")
            R(f"DBSCAN silhouette: {sil:.4f}")
        df['cluster_dbscan'] = db_labels
    except Exception as e:
        P(f"  [WARN] DBSCAN failed: {e}")

    # --- 4d. Cluster Profiling ---
    subheader("4d. Cluster Profiling (Best KMeans)")
    R("\n--- 4d. Cluster Profiling ---")
    for cl in sorted(df['cluster_ext'].unique()):
        cl_df = df[df['cluster_ext'] == cl]
        P(f"\n  Cluster {cl} ({len(cl_df)} matches):")
        R(f"\nCluster {cl} ({len(cl_df)} matches):")
        for feat in avail:
            m = cl_df[feat].mean()
            s = cl_df[feat].std()
            P(f"    {feat:35s}: mean={m:8.3f}, std={s:8.3f}")
        # Most common league
        if 'league' in cl_df.columns:
            top_lg = cl_df['league'].value_counts().head(3)
            P(f"    Top leagues: {dict(top_lg)}")
            R(f"  Top leagues: {dict(top_lg)}")
        # Accuracy
        if 'actual_outcome' in cl_df.columns and 'predicted' in cl_df.columns:
            valid = cl_df[cl_df['actual_outcome'].notna() & cl_df['predicted'].notna()]
            if len(valid) > 0:
                acc = (valid['actual_outcome'] == valid['predicted']).mean() * 100
                line = f"    Prediction accuracy: {acc:.1f}%"
                P(line); R(line)

    # --- 4e. Cluster × Classification ---
    subheader("4e. Cluster × Classification Cross-tab")
    R("\n--- 4e. Cluster × Classification ---")
    if 'classification' in df.columns:
        ct = pd.crosstab(df['cluster_ext'], df['classification'])
        P(ct.to_string())
        R(ct.to_string())

    P("  Section 4 complete.")
    return df


# =============================================================================
# SECTION 5: EDGE CASES
# =============================================================================
def edge_cases_analysis(match_df, finished):
    header("SECTION 5: EDGE CASES & SPECIAL MATCHES")
    R("\n" + "="*70)
    R("SECTION 5: EDGE CASES")
    R("="*70)

    # --- 5a. Zero movement matches ---
    subheader("5a. Matches with Zero Movement")
    R("\n--- 5a. Zero Movement ---")
    total_changes = (
        match_df['n_changes_1'].fillna(0) +
        match_df['n_changes_x'].fillna(0) +
        match_df['n_changes_2'].fillna(0)
    )
    zero_mov = match_df[total_changes == 0]
    P(f"  Matches with zero movement: {len(zero_mov)} ({len(zero_mov)/len(match_df)*100:.1f}%)")
    R(f"Zero movement: {len(zero_mov)} ({len(zero_mov)/len(match_df)*100:.1f}%)")

    zero_fin = zero_mov[zero_mov['match_id'].isin(finished['match_id'])]
    if len(zero_fin) > 0:
        # Use actual_outcome from match_df if present, else merge from finished
        if 'actual_outcome' in zero_fin.columns:
            outcome_dist = zero_fin['actual_outcome'].dropna().value_counts(normalize=True) * 100
        elif 'actual_outcome' in finished.columns:
            zero_fin_merged = zero_fin[['match_id']].merge(finished[['match_id','actual_outcome']].drop_duplicates(), on='match_id', how='left')
            outcome_dist = zero_fin_merged['actual_outcome'].dropna().value_counts(normalize=True) * 100
        else:
            outcome_dist = None
        if outcome_dist is not None:
            P(f"  Outcome distribution (zero-mov finished): {dict(outcome_dist.round(1))}")
            R(f"Outcome dist: {dict(outcome_dist.round(1))}")

    # --- 5b. Extreme movers (>20%) ---
    subheader("5b. Extreme Movers (>20% change)")
    R("\n--- 5b. Extreme Movers ---")
    max_change = match_df[['change_pct_1','change_pct_x','change_pct_2']].abs().max(axis=1)
    extreme = match_df[max_change > 20].copy()
    extreme['max_change'] = max_change[max_change > 20]
    P(f"  Matches with >20% max change: {len(extreme)}")
    R(f"Extreme movers (>20%): {len(extreme)}")
    if len(extreme) > 0:
        extreme_sorted = extreme.nlargest(15, 'max_change')
        P("  Top 15 extreme movers:")
        R("\nTop 15:")
        for _, row in extreme_sorted.iterrows():
            line = f"    {row.get('home','')} vs {row.get('away','')} | {row.get('league','')} | {str(row.get('match_date',''))[:10]} | max_change={row['max_change']:.1f}%"
            P(line); R(line)

    # --- 5c. Margin spikes (>3pp) ---
    subheader("5c. Margin Spikes (>3pp change)")
    R("\n--- 5c. Margin Spikes ---")
    if 'overround_change' in match_df.columns:
        margin_spike = match_df[match_df['overround_change'].abs() > 3]
        P(f"  Matches with overround change > 3pp: {len(margin_spike)}")
        R(f"Margin spikes: {len(margin_spike)}")
        if len(margin_spike) > 0:
            top_margin = margin_spike.nlargest(10, 'overround_change')
            for _, row in top_margin.iterrows():
                line = f"    {row.get('home','')} vs {row.get('away','')} | {row.get('league','')} | OR_change={row['overround_change']:.2f}pp"
                P(line); R(line)

    # --- 5d. Derbies vs Other ---
    subheader("5d. Derbies vs Other Matches")
    R("\n--- 5d. Derbies ---")
    # Derby = both close_1 < 3.0 and close_2 < 3.0
    derbies = match_df[(match_df['close_1'] < 3.0) & (match_df['close_2'] < 3.0)].copy()
    others = match_df[~((match_df['close_1'] < 3.0) & (match_df['close_2'] < 3.0))].copy()
    P(f"  Derbies (both odds < 3.0): {len(derbies)}")
    P(f"  Others: {len(others)}")
    R(f"Derbies: {len(derbies)}, Others: {len(others)}")

    for suffix in ['1', 'x', '2']:
        d_avg = derbies[f'change_pct_{suffix}'].abs().mean()
        o_avg = others[f'change_pct_{suffix}'].abs().mean()
        d_vol = derbies[f'volatility_{suffix}'].mean()
        o_vol = others[f'volatility_{suffix}'].mean()
        line = f"  Outcome {suffix}: Derby avg|chg|={d_avg:.2f}% vs Other={o_avg:.2f}%, Derby vol={d_vol:.4f} vs Other={o_vol:.4f}"
        P(line); R(line)

    # Accuracy comparison — merge only columns not already in derbies/others
    fin_cols = ['match_id']
    if 'actual_outcome' not in derbies.columns:
        fin_cols.append('actual_outcome')
    if 'predicted' not in derbies.columns:
        fin_cols.append('predicted')
    fin_merge = finished[fin_cols].drop_duplicates() if len(fin_cols) > 1 else None

    if fin_merge is not None:
        derby_fin = derbies.merge(fin_merge, on='match_id', how='inner')
        other_fin = others.merge(fin_merge, on='match_id', how='inner')
    else:
        derby_fin = derbies[derbies['match_id'].isin(finished['match_id'])].copy()
        other_fin = others[others['match_id'].isin(finished['match_id'])].copy()

    pred_col = 'predicted' if 'predicted' in derby_fin.columns else None
    actual_col = 'actual_outcome' if 'actual_outcome' in derby_fin.columns else None

    if pred_col and actual_col and len(derby_fin) > 0:
        d_acc = (derby_fin[pred_col] == derby_fin[actual_col]).mean() * 100
        o_acc = (other_fin[pred_col] == other_fin[actual_col]).mean() * 100
        line = f"  Derby prediction accuracy: {d_acc:.1f}% vs Other: {o_acc:.1f}%"
        P(line); R(line)

    P("  Section 5 complete.")


# =============================================================================
# SECTION 6: STRATEGY BACKTESTING
# =============================================================================
def strategy_backtest(match_df, finished, best_gbm, all_features, le):
    header("SECTION 6: STRATEGY BACKTESTING")
    R("\n" + "="*70)
    R("SECTION 6: STRATEGY BACKTESTING")
    R("="*70)

    # Prepare finished matches sorted by date
    fin = finished.sort_values('match_date').copy()
    fin['predicted'] = fin.apply(get_predicted_outcome, axis=1)

    # Add GBM predictions
    avail_feats = [c for c in all_features if c in fin.columns]
    X_fin = fin[avail_feats].fillna(0).replace([np.inf, -np.inf], 0).values
    try:
        proba = best_gbm.predict_proba(X_fin)
        fin['gbm_pred_idx'] = proba.argmax(axis=1)
        fin['gbm_pred'] = le.inverse_transform(fin['gbm_pred_idx'])
        fin['gbm_max_prob'] = proba.max(axis=1)
        # Also get implied probs from closing odds
        for out_label, suffix in [('1', '1'), ('X', 'x'), ('2', '2')]:
            prob_col = f'gbm_prob_{suffix}'
            idx = list(le.classes_).index(out_label) if out_label in le.classes_ else None
            if idx is not None:
                fin[prob_col] = proba[:, idx]
    except Exception as e:
        P(f"  [WARN] GBM prediction failed: {e}")
        fin['gbm_pred'] = None
        fin['gbm_max_prob'] = 0

    def get_odds(row, outcome):
        if outcome == '1': return row.get('close_1', np.nan)
        elif outcome == 'X': return row.get('close_x', np.nan)
        else: return row.get('close_2', np.nan)

    # Time-based split: first 70% train context, last 30% test
    split_idx = int(len(fin) * 0.7)
    test = fin.iloc[split_idx:].copy()
    P(f"  Backtest set: {len(test)} matches (last 30%)")
    R(f"Backtest set: {len(test)} matches")

    strategies = {}

    # S1: Follow SHARP_MONEY
    def run_s1(test_df):
        bets = test_df[test_df['classification'] == 'SHARP_MONEY'].copy()
        bets = bets[bets['predicted'].notna()]
        return bets, bets['predicted']

    # S2: Follow LATE_SHARP (dominant phase = late or pre_match + SHARP/STEAM)
    def run_s2(test_df):
        bets = test_df[
            (test_df['classification'].isin(['SHARP_MONEY', 'STEAM_MOVE'])) &
            (test_df['predicted'].notna())
        ].copy()
        # Use max_abs_change > 3% as proxy for signal strength in late phase
        bets = bets[bets[['change_pct_1','change_pct_x','change_pct_2']].abs().max(axis=1) > 3]
        return bets, bets['predicted']

    # S3: GBM model — highest confidence
    def run_s3(test_df):
        bets = test_df[test_df['gbm_pred'].notna()].copy()
        return bets, bets['gbm_pred']

    # S4: GBM + SHARP filter
    def run_s4(test_df):
        bets = test_df[
            (test_df['gbm_pred'].notna()) &
            (test_df['classification'].isin(['SHARP_MONEY', 'STEAM_MOVE']))
        ].copy()
        return bets, bets['gbm_pred']

    # S5: Contrarian (against TRAP_SNAPBACK)
    def run_s5(test_df):
        bets = test_df[test_df['classification'] == 'TRAP_SNAPBACK'].copy()
        # Bet on outcome where odds ROSE most (opposite of sharp)
        def contrarian_pick(row):
            changes = {
                '1': row.get('change_pct_1', 0) or 0,
                'X': row.get('change_pct_x', 0) or 0,
                '2': row.get('change_pct_2', 0) or 0,
            }
            max_key = max(changes, key=changes.get)
            return max_key if changes[max_key] > 0 else None
        picks = bets.apply(contrarian_pick, axis=1)
        bets = bets[picks.notna()]
        return bets, picks[picks.notna()]

    # S6: Value only (GBM prob > closing implied prob by >5pp)
    def run_s6(test_df):
        bets_list = []
        picks_list = []
        for _, row in test_df.iterrows():
            if pd.isna(row.get('gbm_pred')):
                continue
            pred = row['gbm_pred']
            gbm_prob = row.get('gbm_max_prob', 0)
            odds = get_odds(row, pred)
            if pd.isna(odds) or odds <= 1:
                continue
            impl_prob = 1 / odds
            edge = gbm_prob - impl_prob
            if edge > 0.05:  # 5pp edge
                bets_list.append(row)
                picks_list.append(pred)
        if bets_list:
            return pd.DataFrame(bets_list), pd.Series(picks_list, index=[r.name for r in bets_list])
        return pd.DataFrame(), pd.Series(dtype=str)

    strategy_fns = {
        'S1: Follow SHARP': run_s1,
        'S2: LATE SHARP': run_s2,
        'S3: GBM Full': run_s3,
        'S4: GBM+SHARP': run_s4,
        'S5: Contrarian TRAP': run_s5,
        'S6: Value (edge>5pp)': run_s6,
    }

    # Run each strategy
    all_equity_curves = {}
    strategy_summary = []

    for name, fn in strategy_fns.items():
        subheader(f"Strategy: {name}")
        R(f"\n--- {name} ---")

        try:
            bets_df, picks = fn(test)
        except Exception as e:
            P(f"  Error: {e}")
            continue

        if len(bets_df) == 0 or len(picks) == 0:
            P("  No bets for this strategy")
            R("  No bets")
            continue

        # Align indices
        bets_df = bets_df.copy()
        bets_df['pick'] = picks.values if hasattr(picks, 'values') else picks
        bets_df['pick_odds'] = bets_df.apply(lambda r: get_odds(r, r['pick']), axis=1)
        valid = bets_df[bets_df['pick_odds'].notna() & (bets_df['pick_odds'] > 1)].copy()
        valid['won'] = valid['pick'] == valid['actual_outcome']

        if len(valid) == 0:
            P("  No valid bets")
            continue

        # Calculate metrics
        total_bets = len(valid)
        wins = valid['won'].sum()
        win_rate = wins / total_bets * 100
        avg_odds = valid['pick_odds'].mean()
        total_staked = total_bets  # flat 1 unit
        total_returns = valid.loc[valid['won'], 'pick_odds'].sum()
        roi = (total_returns - total_staked) / total_staked * 100
        profit_flat = roi * 100 / 100  # per 100€ flat

        # Equity curve (flat 100€ stake)
        equity = [10000.0]  # start 10000€
        max_dd = 0
        peak = equity[0]
        losing_streak = 0
        max_losing_streak = 0
        returns_list = []

        for _, row in valid.iterrows():
            stake = 100
            if row['won']:
                equity.append(equity[-1] + stake * (row['pick_odds'] - 1))
                losing_streak = 0
            else:
                equity.append(equity[-1] - stake)
                losing_streak += 1
                max_losing_streak = max(max_losing_streak, losing_streak)
            if equity[-1] > peak:
                peak = equity[-1]
            dd = (peak - equity[-1]) / peak * 100
            max_dd = max(max_dd, dd)
            ret = (equity[-1] / equity[-2]) - 1 if equity[-2] > 0 else 0
            returns_list.append(ret)

        all_equity_curves[name] = equity

        # Sharpe & Sortino
        ret_arr = np.array(returns_list)
        sharpe = ret_arr.mean() / ret_arr.std() * np.sqrt(min(len(ret_arr), 252)) if ret_arr.std() > 1e-10 else 0
        downside = ret_arr[ret_arr < 0]
        sortino = ret_arr.mean() / downside.std() * np.sqrt(min(len(ret_arr), 252)) if len(downside) > 1 and downside.std() > 1e-10 else 0

        final_equity = equity[-1]
        total_profit = final_equity - 10000

        P(f"  Total bets: {total_bets}")
        P(f"  Win rate: {win_rate:.1f}%")
        P(f"  Avg odds: {avg_odds:.2f}")
        P(f"  ROI: {roi:+.2f}%")
        P(f"  Profit (100€ flat): {total_profit:+.0f}€")
        P(f"  Max drawdown: {max_dd:.2f}%")
        P(f"  Max losing streak: {max_losing_streak}")
        P(f"  Sharpe: {sharpe:.3f}")
        P(f"  Sortino: {sortino:.3f}")

        R(f"Bets: {total_bets}, Win rate: {win_rate:.1f}%, Avg odds: {avg_odds:.2f}")
        R(f"ROI: {roi:+.2f}%, Profit: {total_profit:+.0f}€")
        R(f"Max DD: {max_dd:.2f}%, Max losing streak: {max_losing_streak}")
        R(f"Sharpe: {sharpe:.3f}, Sortino: {sortino:.3f}")

        # Monthly breakdown
        if 'match_date' in valid.columns:
            valid_copy = valid.copy()
            valid_copy['month'] = pd.to_datetime(valid_copy['match_date']).dt.to_period('M')
            monthly = valid_copy.groupby('month').agg(
                n_bets=('won', 'size'),
                wins_m=('won', 'sum'),
                returns_m=('pick_odds', lambda x: x[valid_copy.loc[x.index, 'won']].sum() if valid_copy.loc[x.index, 'won'].any() else 0)
            )
            P("  Monthly breakdown:")
            for m, mrow in monthly.iterrows():
                n = int(mrow['n_bets'])
                w = int(mrow['wins_m'])
                mr = mrow['returns_m']
                mroi = (mr - n) / n * 100 if n > 0 else 0
                P(f"    {m}: {n} bets, {w} wins, ROI={mroi:+.1f}%")

        strategy_summary.append({
            'strategy': name,
            'n_bets': total_bets,
            'win_rate': round(win_rate, 1),
            'avg_odds': round(avg_odds, 2),
            'roi_pct': round(roi, 2),
            'profit_eur': round(total_profit, 0),
            'max_drawdown_pct': round(max_dd, 2),
            'max_losing_streak': max_losing_streak,
            'sharpe': round(sharpe, 3),
            'sortino': round(sortino, 3),
        })

    # Save strategy summary
    if strategy_summary:
        pd.DataFrame(strategy_summary).to_csv(os.path.join(DATA_OUT_DIR, 'strategy_backtest.csv'), index=False)
        P("\n  strategy_backtest.csv saved")

    # Combined equity curve plot
    try:
        fig, ax = plt.subplots(figsize=(16, 9))
        for name, eq in all_equity_curves.items():
            ax.plot(range(len(eq)), eq, linewidth=1.5, label=name)
        ax.axhline(10000, color='gray', linestyle='--', alpha=0.5, label='Starting Bankroll')
        ax.set_xlabel('Bet #')
        ax.set_ylabel('Equity (€)')
        ax.set_title('Strategy Equity Curves (100€ Flat Stake)')
        ax.legend(loc='upper left')
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(PLOTS_DIR, 'strategy_equity_curves.png'), dpi=DPI)
        plt.close()
        P("  [PLOT] strategy_equity_curves.png saved")
    except Exception as e:
        P(f"  [WARN] Equity curves plot failed: {e}")

    P("  Section 6 complete.")
    return strategy_summary


# =============================================================================
# SECTION 7: FINAL SUMMARY
# =============================================================================
def final_summary(strategy_summary, match_df, finished):
    header("SECTION 7: FINAL EXECUTIVE SUMMARY")
    R("\n" + "="*70)
    R("SECTION 7: FINAL EXECUTIVE SUMMARY")
    R("="*70)

    if strategy_summary:
        # Best strategy by Sharpe
        best_by_sharpe = max(strategy_summary, key=lambda x: x['sharpe'])
        # Best by ROI
        best_by_roi = max(strategy_summary, key=lambda x: x['roi_pct'])

        R(f"\n=== BEST STRATEGY (Risk-Adjusted) ===")
        R(f"  {best_by_sharpe['strategy']}")
        R(f"  Sharpe: {best_by_sharpe['sharpe']}, Sortino: {best_by_sharpe['sortino']}")
        R(f"  ROI: {best_by_sharpe['roi_pct']:+.2f}%, Max DD: {best_by_sharpe['max_drawdown_pct']:.1f}%")

        P(f"\n  BEST Strategy (Risk-Adjusted): {best_by_sharpe['strategy']}")
        P(f"    Sharpe={best_by_sharpe['sharpe']}, ROI={best_by_sharpe['roi_pct']:+.2f}%")

        R(f"\n=== BEST STRATEGY (Absolute Return) ===")
        R(f"  {best_by_roi['strategy']}")
        R(f"  ROI: {best_by_roi['roi_pct']:+.2f}%, Profit: {best_by_roi['profit_eur']:+.0f}€")

        P(f"  BEST Strategy (ROI): {best_by_roi['strategy']}")
        P(f"    ROI={best_by_roi['roi_pct']:+.2f}%, Profit={best_by_roi['profit_eur']:+.0f}€")

    # Target leagues
    R("\n=== TARGET LEAGUES ===")
    sharp_fin = finished[finished['classification'] == 'SHARP_MONEY']
    if len(sharp_fin) > 0 and 'predicted' in sharp_fin.columns:
        sharp_fin = sharp_fin.copy()
        sharp_fin['correct'] = sharp_fin['predicted'] == sharp_fin['actual_outcome']
        lg_acc = sharp_fin.groupby('league').agg(
            n=('correct', 'size'),
            acc=('correct', 'mean')
        )
        lg_acc = lg_acc[lg_acc['n'] >= 3].sort_values('acc', ascending=False)
        target_leagues = lg_acc[lg_acc['acc'] > 0.5].head(10)
        if len(target_leagues) > 0:
            R("  Leagues with SHARP accuracy > 50%:")
            for lg, row in target_leagues.iterrows():
                R(f"    {lg}: {row['acc']*100:.1f}% ({int(row['n'])} matches)")

    # Timing recommendation
    R("\n=== TIMING RECOMMENDATION ===")
    R("  Focus on late-phase movements (last 2 hours before kick-off)")
    R("  SHARP_MONEY signals in pre_match phase show highest conviction")

    # Bankroll recommendation
    R("\n=== BANKROLL REQUIREMENTS ===")
    if strategy_summary:
        best = best_by_sharpe
        recommended_bankroll = max(100 / (best['max_drawdown_pct'] / 100 + 0.01) * 2, 5000)
        R(f"  Recommended starting bankroll: {recommended_bankroll:.0f}€")
        R(f"  Based on max DD of {best['max_drawdown_pct']:.1f}% requiring 2x safety buffer")
        if best['roi_pct'] > 0:
            monthly_roi = best['roi_pct'] / max(1, best['n_bets'] / 30)
            R(f"  Expected monthly ROI: ~{monthly_roi:.2f}% (highly variable)")
        R(f"  Variance: HIGH — expect extended losing streaks of {best['max_losing_streak']}+ bets")

    R("\n=== REALISTIC EXPECTATIONS ===")
    R("  - Even the best strategy has periods of negative returns")
    R("  - SHARP_MONEY signal is rare (~1.6% of matches) — low volume")
    R("  - GBM model at ~55% accuracy is barely above breakeven at typical odds")
    R("  - Paper-trade for at least 30 days before committing real capital")
    R("  - Never stake >2% of bankroll on a single bet")

    # Strategy comparison table
    if strategy_summary:
        R("\n=== STRATEGY COMPARISON TABLE ===")
        df_s = pd.DataFrame(strategy_summary)
        R(df_s.to_string(index=False))

    P("\n  Executive summary generated.")


# =============================================================================
# MAIN
# =============================================================================
def main():
    start = datetime.now()
    header("DEEP DIVE ANALYSIS — Starting")
    P(f"  Started at: {start.strftime('%Y-%m-%d %H:%M:%S')}")
    R(f"Deep Dive Analysis — {start.strftime('%Y-%m-%d %H:%M:%S')}")

    # Load data
    match_df = load_match_df()
    P(f"  Loading raw CSV data for detailed analysis...")
    master_df = load_master()

    # Prepare finished matches
    finished = get_finished(match_df)
    P(f"  Finished matches with outcome: {len(finished)}")

    # Add predicted if not present
    if 'predicted' not in finished.columns:
        finished['predicted'] = finished.apply(get_predicted_outcome, axis=1)

    gc.collect()

    # SECTION 1: SHARP_MONEY Deep Dive
    sharp_money_deep_dive(match_df, master_df, finished)
    gc.collect()

    # SECTION 2: GBM Model Improvement
    best_gbm, all_features, le, model_df = gbm_model_improvement(match_df, finished)
    gc.collect()

    # SECTION 3: Refined Anomaly Detection
    match_df = refined_anomaly_detection(match_df, finished)
    gc.collect()

    # SECTION 4: Extended Clustering
    match_df = extended_clustering(match_df)
    gc.collect()

    # SECTION 5: Edge Cases
    edge_cases_analysis(match_df, finished)
    gc.collect()

    # SECTION 6: Strategy Backtesting
    strategy_summary = strategy_backtest(match_df, finished, best_gbm, all_features, le)
    gc.collect()

    # SECTION 7: Final Summary
    final_summary(strategy_summary, match_df, finished)

    # Save report
    with open(REPORT_FILE, 'w', encoding='utf-8') as f:
        f.write('\n'.join(report_lines))
    P(f"\n  Report saved to: {REPORT_FILE}")

    # Save enhanced match_df
    match_df.to_csv(os.path.join(DATA_OUT_DIR, 'match_analysis_deep.csv'), index=False)
    P(f"  Enhanced match data saved: {os.path.join(DATA_OUT_DIR, 'match_analysis_deep.csv')}")

    end = datetime.now()
    P(f"\n  Deep dive completed at: {end.strftime('%Y-%m-%d %H:%M:%S')}")
    P(f"  Duration: {end - start}")
    P(f"  Plots in: {PLOTS_DIR}")
    P(f"  Data in: {DATA_OUT_DIR}")


if __name__ == '__main__':
    main()
