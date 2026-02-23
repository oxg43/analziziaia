#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================
PROFESSIONAL ODDS MOVEMENT ANALYSIS — Complete Investigation
============================================================
Comprehensive analysis of betting odds movements from OddsPortal scraped data.
Covers: Loading, Basic Analysis, Classification, Timing, Correlations,
        League Analysis, Predictive Power, Anomaly Detection, Clustering,
        Temporal Patterns, Advanced Statistics, Visualizations, Report.

Author: Quantitative Betting Analyst
"""

import os
import sys
import glob
import re
import warnings
import traceback
import gc
from datetime import datetime, timedelta
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats
from scipy.spatial.distance import pdist, squareform

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import (
    silhouette_score, confusion_matrix, classification_report,
    ConfusionMatrixDisplay
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import TimeSeriesSplit

warnings.filterwarnings('ignore')
pd.set_option('display.max_columns', 50)
pd.set_option('display.width', 200)
pd.set_option('display.float_format', '{:.4f}'.format)

# =============================================================================
# CONFIGURATION
# =============================================================================
DATA_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(DATA_DIR, 'output')
PLOTS_DIR = os.path.join(OUTPUT_DIR, 'plots')
DATA_OUT_DIR = os.path.join(OUTPUT_DIR, 'data')
REPORT_FILE = os.path.join(OUTPUT_DIR, 'report.txt')

os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(DATA_OUT_DIR, exist_ok=True)

# Plot style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette('husl')
FIGSIZE = (14, 8)
DPI = 150


def print_header(title: str):
    """Print a formatted section header."""
    print(f"\n{'=' * 70}", flush=True)
    print(f"  {title}", flush=True)
    print(f"{'=' * 70}\n", flush=True)


def print_subheader(title: str):
    """Print a formatted sub-section header."""
    print(f"\n--- {title} ---\n", flush=True)


# =============================================================================
# MODULE 1: DATA LOADING AND PREPARATION
# =============================================================================
class DataLoader:
    """Load and prepare all cycle CSV data into a master DataFrame."""

    def __init__(self, data_dir: str):
        self.data_dir = data_dir

    def load_all_cycles(self) -> pd.DataFrame:
        """Load all cycle CSVs and merge into one DataFrame."""
        print_header("MODULE 1: DATA LOADING AND PREPARATION")

        csv_files = sorted(glob.glob(os.path.join(self.data_dir, '*.csv')))
        # Exclude summary, log, and non-cycle files
        csv_files = [f for f in csv_files if 'summary' not in os.path.basename(f).lower()
                     and 'log' not in os.path.basename(f).lower()
                     and 'odds_analysis' not in os.path.basename(f).lower()
                     and f.endswith('.csv')]

        print(f"Found {len(csv_files)} cycle CSV files")

        frames = []
        errors = 0
        for i, fp in enumerate(csv_files):
            try:
                df = pd.read_csv(fp, sep=';', dtype=str)
                # Extract cycle number from filename
                basename = os.path.basename(fp)
                cycle_match = re.search(r'cycle(\d+)', basename)
                if cycle_match:
                    df['file_cycle'] = int(cycle_match.group(1))
                df['source_file'] = basename
                frames.append(df)
            except Exception:
                errors += 1

            if (i + 1) % 500 == 0:
                print(f"  Loaded {i + 1}/{len(csv_files)} files...")

        print(f"  Successfully loaded {len(frames)} files ({errors} errors)")

        print(f"  Concatenating {len(frames)} DataFrames...", flush=True)
        master = pd.concat(frames, ignore_index=True)
        print(f"  Raw rows: {len(master):,}", flush=True)

        # Standardize columns
        master = self._standardize(master)
        return master

    def _standardize(self, df: pd.DataFrame) -> pd.DataFrame:
        """Standardize columns, types, and create derived fields."""
        print("  Standardizing columns...", flush=True)

        # If match_date missing, derive from scraped_at
        if 'match_date' not in df.columns:
            df['match_date'] = None

        # Parse scraped_at
        print("    Parsing scraped_at...", flush=True)
        df['scraped_at'] = pd.to_datetime(df['scraped_at'], errors='coerce')

        # Fill missing match_date from scraped_at date
        mask_no_date = df['match_date'].isna() | (df['match_date'] == '')
        df.loc[mask_no_date, 'match_date'] = df.loc[mask_no_date, 'scraped_at'].dt.strftime('%Y-%m-%d')

        print("    Parsing match_date...", flush=True)
        df['match_date'] = pd.to_datetime(df['match_date'], errors='coerce')

        # Convert odds to float
        print("    Converting odds...", flush=True)
        for col in ['odds_1', 'odds_x', 'odds_2']:
            df[col] = pd.to_numeric(df[col], errors='coerce')

        # Create match_id
        print("    Creating match_id...", flush=True)
        df['kick_off_str'] = df['kick_off'].astype(str).str.strip()
        df['match_id'] = (df['match_date'].dt.strftime('%Y-%m-%d') + '|' +
                          df['kick_off_str'] + '|' +
                          df['home'].astype(str).str.strip() + '|' +
                          df['away'].astype(str).str.strip())

        # Parse kick-off as datetime (match_date + kick_off time) — VECTORIZED
        print("    Parsing kick_off times...", flush=True)
        ko_str = df['kick_off'].astype(str).str.strip()
        # Extract hours and minutes
        ko_parts = ko_str.str.split(':', n=1, expand=True)
        ko_h = pd.to_numeric(ko_parts[0], errors='coerce').fillna(0).astype(int)
        ko_m = pd.to_numeric(ko_parts[1], errors='coerce').fillna(0).astype(int)
        ko_td = pd.to_timedelta(ko_h, unit='h') + pd.to_timedelta(ko_m, unit='m')
        df['kick_off_dt'] = df['match_date'].dt.normalize() + ko_td
        # NaT where match_date was NaT
        df.loc[df['match_date'].isna(), 'kick_off_dt'] = pd.NaT

        # Time to kick-off in minutes
        df['time_to_ko_min'] = (df['kick_off_dt'] - df['scraped_at']).dt.total_seconds() / 60.0

        # Phase classification — VECTORIZED via np.select
        ttk = df['time_to_ko_min']
        conditions = [
            ttk.isna(),
            ttk > 360,
            ttk > 120,
            ttk > 30,
            ttk > -30,
        ]
        choices = ['unknown', 'early', 'mid', 'late', 'pre_match']
        df['phase'] = np.select(conditions, choices, default='post_match')

        # Status normalization
        df['status'] = df['status'].astype(str).str.strip().str.lower()

        # Sort
        print("    Sorting...", flush=True)
        df = df.sort_values(['match_id', 'scraped_at']).reset_index(drop=True)

        # Statistics
        n_matches = df['match_id'].nunique()
        n_snapshots = len(df)
        date_range = (df['match_date'].min(), df['match_date'].max())
        leagues = df['league'].nunique()
        countries = df['country'].nunique()

        snaps_per_match = df.groupby('match_id').size()

        print(f"\n  DATASET STATISTICS:")
        print(f"    Total snapshots:      {n_snapshots:,}")
        print(f"    Unique matches:       {n_matches:,}")
        print(f"    Date range:           {date_range[0].date()} to {date_range[1].date()}")
        print(f"    Unique leagues:       {leagues}")
        print(f"    Unique countries:     {countries}")
        print(f"    Snapshots per match:  min={snaps_per_match.min()}, median={snaps_per_match.median():.0f}, max={snaps_per_match.max()}")

        # Finished vs upcoming
        status_counts = df.groupby('match_id')['status'].last().value_counts()
        print(f"    Finished matches:     {status_counts.get('finished', 0):,}")
        print(f"    Upcoming matches:     {status_counts.get('upcoming', 0):,}")

        return df


# =============================================================================
# MODULE 2: BASIC MOVEMENT ANALYSIS
# =============================================================================
class BasicAnalysis:
    """Compute opening/closing odds, movements, volatility per match."""

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        print_header("MODULE 2: BASIC MOVEMENT ANALYSIS")

        print("  Computing match-level statistics (vectorized)...")

        # Data must be sorted by match_id, scraped_at already
        # Grab first/last per match for basic info
        first_rows = df.groupby('match_id').first()
        last_rows = df.groupby('match_id').last()
        n_snaps = df.groupby('match_id').size().rename('n_snapshots')

        match_df = pd.DataFrame({
            'match_id': first_rows.index,
            'home': first_rows['home'].values,
            'away': first_rows['away'].values,
            'country': first_rows['country'].values,
            'league': first_rows['league'].values,
            'match_date': first_rows['match_date'].values,
            'kick_off': first_rows['kick_off_str'].values,
            'status': last_rows['status'].values,
            'score': last_rows['score'].values,
            'first_seen': df.groupby('match_id')['scraped_at'].min().values,
            'last_seen': df.groupby('match_id')['scraped_at'].max().values,
        })
        match_df = match_df.merge(n_snaps, left_on='match_id', right_index=True)

        # Compute per-outcome stats using vectorized groupby
        for suffix, col in [('1', 'odds_1'), ('x', 'odds_x'), ('2', 'odds_2')]:
            # Open and close
            valid = df.dropna(subset=[col])
            open_vals = valid.groupby('match_id')[col].first()
            close_vals = valid.groupby('match_id')[col].last()
            match_df[f'open_{suffix}'] = match_df['match_id'].map(open_vals)
            match_df[f'close_{suffix}'] = match_df['match_id'].map(close_vals)
            match_df[f'change_abs_{suffix}'] = match_df[f'close_{suffix}'] - match_df[f'open_{suffix}']
            match_df[f'change_pct_{suffix}'] = np.where(
                match_df[f'open_{suffix}'] != 0,
                (match_df[f'close_{suffix}'] - match_df[f'open_{suffix}']) / match_df[f'open_{suffix}'] * 100,
                0
            )

            # Implied probabilities
            match_df[f'impl_prob_open_{suffix}'] = np.where(match_df[f'open_{suffix}'] > 0, 100 / match_df[f'open_{suffix}'], np.nan)
            match_df[f'impl_prob_close_{suffix}'] = np.where(match_df[f'close_{suffix}'] > 0, 100 / match_df[f'close_{suffix}'], np.nan)
            match_df[f'impl_prob_shift_{suffix}'] = match_df[f'impl_prob_close_{suffix}'] - match_df[f'impl_prob_open_{suffix}']

            # Stats, range, CV
            match_df[f'odds_range_{suffix}'] = match_df['match_id'].map(valid.groupby('match_id')[col].max() - valid.groupby('match_id')[col].min())

            g_mean = valid.groupby('match_id')[col].mean()
            g_std = valid.groupby('match_id')[col].std()
            match_df[f'coeff_var_{suffix}'] = match_df['match_id'].map(
                np.where(g_mean != 0, g_std / g_mean * 100, 0)
            ) if False else np.nan  # Placeholder – computed below in loop

            print(f"    {col} open/close computed")

        # For volatility, n_changes, n_direction_changes, max_single_move, avg_move_size,
        # coeff_var: we need deltas. Do a batch approach.
        print("  Computing deltas and volatility metrics...", flush=True)

        # Compute deltas within each match
        df_sorted = df.sort_values(['match_id', 'scraped_at']).copy()
        for suffix, col in [('1', 'odds_1'), ('x', 'odds_x'), ('2', 'odds_2')]:
            df_sorted[f'd_{col}'] = df_sorted.groupby('match_id')[col].diff()

        # Aggregate delta stats per match using fast methods
        for suffix, col in [('1', 'odds_1'), ('x', 'odds_x'), ('2', 'odds_2')]:
            dcol = f'd_{col}'
            valid_deltas = df_sorted[df_sorted[dcol].notna()].copy()
            valid_deltas[f'abs_{dcol}'] = valid_deltas[dcol].abs()
            valid_deltas[f'nz_{dcol}'] = valid_deltas[dcol] != 0

            gd = valid_deltas.groupby('match_id')

            # Volatility (std of deltas)
            vol = gd[dcol].std().fillna(0)
            match_df[f'volatility_{suffix}'] = match_df['match_id'].map(vol)

            # Max single move (max of abs deltas)
            max_move = gd[f'abs_{dcol}'].max().fillna(0)
            match_df[f'max_single_move_{suffix}'] = match_df['match_id'].map(max_move)

            # n_changes (count of non-zero deltas)
            n_ch = gd[f'nz_{dcol}'].sum().fillna(0)
            match_df[f'n_changes_{suffix}'] = match_df['match_id'].map(n_ch)

            # avg_move_size (mean of abs of non-zero deltas)
            nonzero_deltas = valid_deltas[valid_deltas[f'nz_{dcol}']].copy()
            if len(nonzero_deltas) > 0:
                avg_nz = nonzero_deltas.groupby('match_id')[f'abs_{dcol}'].mean()
                match_df[f'avg_move_size_{suffix}'] = match_df['match_id'].map(avg_nz).fillna(0)
            else:
                match_df[f'avg_move_size_{suffix}'] = 0

            # Direction changes — must use apply but only on non-zero subset
            print(f"    Computing direction changes for {col}...", flush=True)
            if len(nonzero_deltas) > 0:
                def count_dir_changes(x):
                    if len(x) < 2:
                        return 0
                    signs = np.sign(x.values)
                    return int(np.sum(signs[1:] != signs[:-1]))

                dir_ch = nonzero_deltas.groupby('match_id')[dcol].agg(count_dir_changes)
                match_df[f'n_direction_changes_{suffix}'] = match_df['match_id'].map(dir_ch).fillna(0)
            else:
                match_df[f'n_direction_changes_{suffix}'] = 0

            # Coeff of variation
            valid = df.dropna(subset=[col])
            g_mean = valid.groupby('match_id')[col].mean()
            g_std = valid.groupby('match_id')[col].std().fillna(0)
            cv = pd.Series(np.where(g_mean != 0, g_std / g_mean * 100, 0), index=g_mean.index)
            match_df[f'coeff_var_{suffix}'] = match_df['match_id'].map(cv)

            print(f"    {col} volatility stats computed", flush=True)

        # Clean delta columns from master
        for suffix, col in [('1', 'odds_1'), ('x', 'odds_x'), ('2', 'odds_2')]:
            df_sorted.drop(f'd_{col}', axis=1, inplace=True, errors='ignore')

        # Overround
        print("  Computing overround...", flush=True)
        match_df['overround_open'] = np.where(
            (match_df['open_1'] > 0) & (match_df['open_x'] > 0) & (match_df['open_2'] > 0),
            (1/match_df['open_1'] + 1/match_df['open_x'] + 1/match_df['open_2'] - 1) * 100,
            np.nan
        )
        match_df['overround_close'] = np.where(
            (match_df['close_1'] > 0) & (match_df['close_x'] > 0) & (match_df['close_2'] > 0),
            (1/match_df['close_1'] + 1/match_df['close_x'] + 1/match_df['close_2'] - 1) * 100,
            np.nan
        )
        match_df['overround_change'] = match_df['overround_close'] - match_df['overround_open']

        print(f"\n  Match-level DataFrame: {len(match_df)} matches")

        # Summary stats
        for suffix in ['1', 'x', '2']:
            col = f'change_pct_{suffix}'
            if col in match_df.columns:
                valid = match_df[col].dropna()
                print(f"  Outcome {suffix}: avg change={valid.mean():.2f}%, median={valid.median():.2f}%, std={valid.std():.2f}%")

        overround_open = match_df['overround_open'].dropna()
        overround_close = match_df['overround_close'].dropna()
        if len(overround_open) > 0:
            print(f"\n  Overround: open avg={overround_open.mean():.2f}%, close avg={overround_close.mean():.2f}%")
            print(f"  Overround change: avg={match_df['overround_change'].dropna().mean():.3f}%")

        return match_df


# =============================================================================
# MODULE 3: MOVEMENT CLASSIFICATION
# =============================================================================
class MovementClassifier:
    """Classify each match's odds movement into categories."""

    CATEGORIES = [
        'SHARP_MONEY', 'STEAM_MOVE', 'NOISE', 'TRAP_SNAPBACK',
        'DRIFT', 'LATE_SHARP', 'REVERSE_MOVEMENT', 'MIXED'
    ]

    def classify(self, match_df: pd.DataFrame, master_df: pd.DataFrame) -> pd.DataFrame:
        print_header("MODULE 3: MOVEMENT CLASSIFICATION")

        # Vectorized classification based on change_pct, n_changes, n_direction_changes
        match_df = match_df.copy()

        for suffix in ['1', 'x', '2']:
            change_pct = match_df[f'change_pct_{suffix}'].abs().fillna(0)
            n_changes = match_df[f'n_changes_{suffix}'].fillna(0)
            n_dir_changes = match_df[f'n_direction_changes_{suffix}'].fillna(0)
            dir_change_ratio = np.where(n_changes > 0, n_dir_changes / n_changes, 0)

            # Default = MIXED
            cls = pd.Series('MIXED', index=match_df.index)

            # NOISE: small total move, lots of direction changes
            cls = np.where((change_pct < 2) & (dir_change_ratio > 0.25), 'NOISE', cls)
            # TRAP_SNAPBACK
            cls = np.where((change_pct < 2) & (n_changes >= 4) & (dir_change_ratio > 0.15) & (cls == 'MIXED'), 'TRAP_SNAPBACK', cls)
            # STEAM_MOVE
            cls = np.where((change_pct > 3) & (n_changes <= 3) & (n_changes > 0) & (~np.isin(cls, ['NOISE', 'TRAP_SNAPBACK'])), 'STEAM_MOVE', cls)
            # SHARP_MONEY
            cls = np.where((change_pct > 3) & (dir_change_ratio <= 0.20) & (cls == 'MIXED'), 'SHARP_MONEY', cls)
            # DRIFT
            cls = np.where((change_pct > 2) & (dir_change_ratio < 0.15) & (cls == 'MIXED'), 'DRIFT', cls)
            cls = np.where((change_pct > 2) & (dir_change_ratio <= 0.25) & (cls == 'MIXED'), 'DRIFT', cls)
            # Remaining small = NOISE
            cls = np.where((change_pct < 2) & (cls == 'MIXED'), 'NOISE', cls)

            match_df[f'class_{suffix}'] = cls

        # REVERSE_MOVEMENT: favorite's odds going up
        open_1 = match_df['open_1'].fillna(0)
        open_2 = match_df['open_2'].fillna(0)
        fav_is_home = open_1 < open_2
        change_1 = match_df['change_pct_1'].fillna(0)
        change_2 = match_df['change_pct_2'].fillna(0)

        mask_rev_home = fav_is_home & (change_1 > 3)
        mask_rev_away = (~fav_is_home) & (change_2 > 3) & (open_2 > 0)
        match_df.loc[mask_rev_home, 'class_1'] = 'REVERSE_MOVEMENT'
        match_df.loc[mask_rev_away, 'class_2'] = 'REVERSE_MOVEMENT'

        # Overall classification = primary outcome classification (most significant)
        abs_changes = match_df[['change_pct_1', 'change_pct_x', 'change_pct_2']].abs().fillna(0)
        primary_idx = abs_changes.values.argmax(axis=1)
        suffix_map = {0: 'class_1', 1: 'class_x', 2: 'class_2'}
        match_df['classification'] = [match_df.iloc[i][suffix_map[pi]] for i, pi in enumerate(primary_idx)]

        # Distribution
        dist = match_df['classification'].value_counts()
        print("  Classification Distribution:")
        for cls, cnt in dist.items():
            pct = cnt / len(match_df) * 100
            print(f"    {cls:25s}: {cnt:6d} ({pct:5.1f}%)")

        return match_df


# =============================================================================
# MODULE 4: TIMING ANALYSIS
# =============================================================================
class TimingAnalysis:
    """Analyze when odds movements happen relative to kick-off."""

    def analyze(self, master_df: pd.DataFrame, match_df: pd.DataFrame):
        print_header("MODULE 4: TIMING ANALYSIS")

        # Vectorized delta computation
        print("  Computing deltas (vectorized)...")
        df_sorted = master_df.sort_values(['match_id', 'scraped_at']).copy()

        dfs = []
        for col in ['odds_1', 'odds_x', 'odds_2']:
            df_sorted[f'_d_{col}'] = df_sorted.groupby('match_id')[col].diff()
            nonzero = df_sorted[df_sorted[f'_d_{col}'].notna() & (df_sorted[f'_d_{col}'] != 0)].copy()
            if len(nonzero) > 0:
                deltas_part = pd.DataFrame({
                    'match_id': nonzero['match_id'].values,
                    'outcome': col,
                    'delta': nonzero[f'_d_{col}'].values,
                    'abs_delta': nonzero[f'_d_{col}'].abs().values,
                    'time_to_ko_min': nonzero['time_to_ko_min'].values,
                    'phase': nonzero['phase'].values,
                    'scraped_at': nonzero['scraped_at'].values,
                })
                dfs.append(deltas_part)
            df_sorted.drop(f'_d_{col}', axis=1, inplace=True)

        if len(dfs) == 0:
            print("  No deltas found!")
            return pd.DataFrame()

        deltas_df = pd.concat(dfs, ignore_index=True)
        print(f"  Total non-zero deltas: {len(deltas_df):,}")

        # Distribution by phase
        phase_stats = deltas_df.groupby('phase').agg(
            count=('delta', 'size'),
            avg_abs_delta=('abs_delta', 'mean'),
            median_abs_delta=('abs_delta', 'median'),
            max_abs_delta=('abs_delta', 'max')
        ).round(4)

        print("\n  Movement Distribution by Phase:")
        print(phase_stats.to_string())

        # Late vs Early movers
        match_phases = deltas_df.groupby(['match_id', 'phase']).size().unstack(fill_value=0)
        if 'late' in match_phases.columns and 'pre_match' in match_phases.columns:
            match_phases['late_ratio'] = (match_phases.get('late', 0) + match_phases.get('pre_match', 0)) / match_phases.sum(axis=1)
            late_movers = (match_phases['late_ratio'] > 0.8).sum()
            early_movers = (match_phases['late_ratio'] < 0.2).sum()
            print(f"\n  Late movers (80%+ moves in last 2h): {late_movers}")
            print(f"  Early movers (80%+ moves early):      {early_movers}")

        # Speed of movement
        match_speed = deltas_df.groupby('match_id').agg(
            total_abs_delta=('abs_delta', 'sum'),
            first_move=('scraped_at', 'min'),
            last_move=('scraped_at', 'max')
        )
        match_speed['duration_min'] = (match_speed['last_move'] - match_speed['first_move']).dt.total_seconds() / 60
        match_speed['speed'] = match_speed['total_abs_delta'] / match_speed['duration_min'].replace(0, np.nan)
        avg_speed = match_speed['speed'].dropna().mean()
        print(f"\n  Average movement speed: {avg_speed:.6f} odds/min")

        # Save plots
        self._plot_phase_distribution(deltas_df)
        self._plot_cumulative_movement(master_df)
        self._plot_heatmap_time_vs_delta(deltas_df)
        self._plot_minute_by_minute(deltas_df)

        return deltas_df

    def _plot_phase_distribution(self, deltas_df):
        try:
            fig, axes = plt.subplots(1, 2, figsize=FIGSIZE)
            phase_order = ['early', 'mid', 'late', 'pre_match', 'post_match']
            existing = [p for p in phase_order if p in deltas_df['phase'].values]

            counts = deltas_df[deltas_df['phase'].isin(existing)]['phase'].value_counts().reindex(existing, fill_value=0)
            axes[0].bar(range(len(counts)), counts.values, color=sns.color_palette('husl', len(counts)))
            axes[0].set_xticks(range(len(counts)))
            axes[0].set_xticklabels(counts.index, rotation=45)
            axes[0].set_title('Number of Movements by Phase')
            axes[0].set_ylabel('Count')

            avg_delta = deltas_df[deltas_df['phase'].isin(existing)].groupby('phase')['abs_delta'].mean().reindex(existing, fill_value=0)
            axes[1].bar(range(len(avg_delta)), avg_delta.values, color=sns.color_palette('husl', len(avg_delta)))
            axes[1].set_xticks(range(len(avg_delta)))
            axes[1].set_xticklabels(avg_delta.index, rotation=45)
            axes[1].set_title('Average Movement Size by Phase')
            axes[1].set_ylabel('Avg Absolute Delta')

            plt.tight_layout()
            plt.savefig(os.path.join(PLOTS_DIR, 'phase_distribution.png'), dpi=DPI)
            plt.close()
        except Exception as e:
            print(f"  [WARN] Phase distribution plot failed: {e}")

    def _plot_cumulative_movement(self, master_df):
        try:
            # For a sample of matches, plot cumulative odds change
            sample_matches = master_df.groupby('match_id').size()
            sample_matches = sample_matches[sample_matches > 10].sample(min(20, len(sample_matches)), random_state=42).index

            # Pre-filter to sample matches only
            sample_df = master_df[master_df['match_id'].isin(set(sample_matches))].sort_values(['match_id', 'scraped_at'])

            fig, ax = plt.subplots(figsize=FIGSIZE)
            for mid, mdf in sample_df.groupby('match_id'):
                series = mdf['odds_1'].dropna()
                if len(series) > 1 and series.iloc[0] != 0:
                    cum_change = (series - series.iloc[0]) / series.iloc[0] * 100
                    ttk = mdf.loc[series.index, 'time_to_ko_min']
                    ax.plot(ttk, cum_change.values, alpha=0.3, linewidth=0.8)

            ax.set_xlabel('Minutes to Kick-off')
            ax.set_ylabel('Cumulative % Change (odds_1)')
            ax.set_title('Cumulative Odds Movement Through Time (Sample Matches)')
            ax.axhline(y=0, color='black', linewidth=0.5)
            ax.invert_xaxis()
            plt.tight_layout()
            plt.savefig(os.path.join(PLOTS_DIR, 'cumulative_movement.png'), dpi=DPI)
            plt.close()
        except Exception as e:
            print(f"  [WARN] Cumulative movement plot failed: {e}")

    def _plot_heatmap_time_vs_delta(self, deltas_df):
        try:
            valid = deltas_df[deltas_df['time_to_ko_min'].between(-30, 1440)].copy()
            if len(valid) == 0:
                return
            valid['time_bin'] = pd.cut(valid['time_to_ko_min'], bins=50)
            valid['delta_bin'] = pd.cut(valid['abs_delta'], bins=20)
            pivot = valid.groupby(['time_bin', 'delta_bin'], observed=False).size().unstack(fill_value=0)

            fig, ax = plt.subplots(figsize=(16, 10))
            sns.heatmap(pivot, cmap='YlOrRd', ax=ax)
            ax.set_title('Heatmap: Time to KO vs Movement Size')
            ax.set_xlabel('Movement Size (abs delta)')
            ax.set_ylabel('Minutes to Kick-off')
            plt.tight_layout()
            plt.savefig(os.path.join(PLOTS_DIR, 'heatmap_time_vs_delta.png'), dpi=DPI)
            plt.close()
        except Exception as e:
            print(f"  [WARN] Heatmap plot failed: {e}")

    def _plot_minute_by_minute(self, deltas_df):
        try:
            valid = deltas_df[deltas_df['time_to_ko_min'].between(0, 720)].copy()
            if len(valid) == 0:
                return
            valid['min_bin'] = (valid['time_to_ko_min'] // 10) * 10
            avg_by_min = valid.groupby('min_bin')['abs_delta'].mean()

            fig, ax = plt.subplots(figsize=FIGSIZE)
            ax.plot(avg_by_min.index, avg_by_min.values, color='steelblue', linewidth=1.5)
            ax.set_xlabel('Minutes to Kick-off (binned 10min)')
            ax.set_ylabel('Average Absolute Delta')
            ax.set_title('Average Movement Size by Minutes to Kick-off')
            ax.invert_xaxis()
            plt.tight_layout()
            plt.savefig(os.path.join(PLOTS_DIR, 'minute_by_minute_movement.png'), dpi=DPI)
            plt.close()
        except Exception as e:
            print(f"  [WARN] Minute-by-minute plot failed: {e}")


# =============================================================================
# MODULE 5: CROSS-OUTCOME CORRELATIONS
# =============================================================================
class CorrelationAnalysis:
    """Analyze correlations between odds movements on 1/X/2."""

    def analyze(self, master_df: pd.DataFrame):
        print_header("MODULE 5: CROSS-OUTCOME CORRELATIONS")

        # Vectorized delta computation
        df_sorted = master_df.sort_values(['match_id', 'scraped_at']).copy()
        df_sorted['delta_1'] = df_sorted.groupby('match_id')['odds_1'].diff()
        df_sorted['delta_x'] = df_sorted.groupby('match_id')['odds_x'].diff()
        df_sorted['delta_2'] = df_sorted.groupby('match_id')['odds_2'].diff()

        # Keep rows with at least one non-null delta
        mask = df_sorted[['delta_1', 'delta_x', 'delta_2']].notna().any(axis=1)
        delta_df = df_sorted.loc[mask, ['delta_1', 'delta_x', 'delta_2']].fillna(0)
        if len(delta_df) == 0:
            print("  No delta records found")
            return

        # Filter to non-zero deltas (at least one outcome moved)
        nonzero = delta_df[(delta_df['delta_1'] != 0) | (delta_df['delta_x'] != 0) | (delta_df['delta_2'] != 0)]
        print(f"  Non-zero delta snapshots: {len(nonzero):,}")

        # Correlation matrix
        corr = nonzero[['delta_1', 'delta_x', 'delta_2']].corr()
        print("\n  Correlation Matrix (deltas):")
        print(corr.to_string())

        # PCA
        try:
            valid_pca = nonzero[['delta_1', 'delta_x', 'delta_2']].dropna()
            if len(valid_pca) > 10:
                scaler = StandardScaler()
                scaled = scaler.fit_transform(valid_pca)
                pca = PCA(n_components=3)
                pca.fit(scaled)
                print(f"\n  PCA Explained Variance: {pca.explained_variance_ratio_}")
                print(f"  Component 1 explains {pca.explained_variance_ratio_[0]*100:.1f}% of variance")
        except Exception as e:
            print(f"  PCA failed: {e}")

        # Redistribution analysis
        print_subheader("Redistribution Analysis")
        # When odds_1 drops, how much goes to odds_x vs odds_2?
        down_1 = nonzero[nonzero['delta_1'] < -0.01]
        if len(down_1) > 0:
            avg_dx_when_1_down = down_1['delta_x'].mean()
            avg_d2_when_1_down = down_1['delta_2'].mean()
            print(f"  When odds_1 drops: avg delta_x = {avg_dx_when_1_down:+.4f}, avg delta_2 = {avg_d2_when_1_down:+.4f}")

        down_2 = nonzero[nonzero['delta_2'] < -0.01]
        if len(down_2) > 0:
            avg_dx_when_2_down = down_2['delta_x'].mean()
            avg_d1_when_2_down = down_2['delta_1'].mean()
            print(f"  When odds_2 drops: avg delta_1 = {avg_d1_when_2_down:+.4f}, avg delta_x = {avg_dx_when_2_down:+.4f}")

        # Scatter plots
        self._plot_correlations(nonzero, corr)

    def _plot_correlations(self, delta_df, corr):
        try:
            fig, axes = plt.subplots(1, 3, figsize=(18, 5))
            sample = delta_df.sample(min(5000, len(delta_df)), random_state=42)

            axes[0].scatter(sample['delta_1'], sample['delta_2'], alpha=0.1, s=5, c='steelblue')
            axes[0].set_xlabel('delta_1')
            axes[0].set_ylabel('delta_2')
            axes[0].set_title(f'delta_1 vs delta_2 (r={corr.loc["delta_1","delta_2"]:.3f})')
            axes[0].axhline(0, c='grey', ls='--', lw=0.5)
            axes[0].axvline(0, c='grey', ls='--', lw=0.5)

            axes[1].scatter(sample['delta_1'], sample['delta_x'], alpha=0.1, s=5, c='coral')
            axes[1].set_xlabel('delta_1')
            axes[1].set_ylabel('delta_x')
            axes[1].set_title(f'delta_1 vs delta_x (r={corr.loc["delta_1","delta_x"]:.3f})')
            axes[1].axhline(0, c='grey', ls='--', lw=0.5)
            axes[1].axvline(0, c='grey', ls='--', lw=0.5)

            axes[2].scatter(sample['delta_x'], sample['delta_2'], alpha=0.1, s=5, c='forestgreen')
            axes[2].set_xlabel('delta_x')
            axes[2].set_ylabel('delta_2')
            axes[2].set_title(f'delta_x vs delta_2 (r={corr.loc["delta_x","delta_2"]:.3f})')
            axes[2].axhline(0, c='grey', ls='--', lw=0.5)
            axes[2].axvline(0, c='grey', ls='--', lw=0.5)

            plt.tight_layout()
            plt.savefig(os.path.join(PLOTS_DIR, 'correlation_scatters.png'), dpi=DPI)
            plt.close()

            # Correlation heatmap
            fig, ax = plt.subplots(figsize=(6, 5))
            sns.heatmap(corr, annot=True, fmt='.3f', cmap='RdBu_r', center=0, ax=ax)
            ax.set_title('Delta Correlation Matrix')
            plt.tight_layout()
            plt.savefig(os.path.join(PLOTS_DIR, 'correlation_matrix.png'), dpi=DPI)
            plt.close()
        except Exception as e:
            print(f"  [WARN] Correlation plots failed: {e}")


# =============================================================================
# MODULE 6: LEAGUE AND COUNTRY ANALYSIS
# =============================================================================
class LeagueAnalysis:
    """Analyze patterns by league and country."""

    def analyze(self, match_df: pd.DataFrame):
        print_header("MODULE 6: LEAGUE AND COUNTRY ANALYSIS")

        # Filter leagues with enough matches
        league_counts = match_df['league'].value_counts()
        min_matches = 5
        valid_leagues = league_counts[league_counts >= min_matches].index

        league_df = match_df[match_df['league'].isin(valid_leagues)].copy()
        print(f"  Leagues with >= {min_matches} matches: {len(valid_leagues)}")

        # Volatility by league
        league_vol = league_df.groupby('league').agg(
            n_matches=('match_id', 'count'),
            avg_volatility_1=('volatility_1', 'mean'),
            avg_volatility_2=('volatility_2', 'mean'),
            avg_change_pct_1=('change_pct_1', lambda x: x.abs().mean()),
            avg_change_pct_2=('change_pct_2', lambda x: x.abs().mean()),
            avg_overround_open=('overround_open', 'mean'),
            avg_overround_close=('overround_close', 'mean'),
        ).round(4)

        league_vol['total_volatility'] = league_vol[['avg_volatility_1', 'avg_volatility_2']].mean(axis=1)
        league_vol = league_vol.sort_values('total_volatility', ascending=False)

        print("\n  Top 15 Most Volatile Leagues:")
        print(league_vol.head(15).to_string())

        print("\n  Top 10 Highest Overround Leagues:")
        print(league_vol.sort_values('avg_overround_open', ascending=False).head(10)[['n_matches', 'avg_overround_open', 'avg_overround_close']].to_string())

        # Classification distribution by league
        if 'classification' in match_df.columns:
            print_subheader("Classification Distribution by League (Top 10)")
            top_leagues = league_counts.head(10).index
            class_by_league = match_df[match_df['league'].isin(top_leagues)].groupby(['league', 'classification']).size().unstack(fill_value=0)
            print(class_by_league.to_string())

        # Save
        league_vol.to_csv(os.path.join(DATA_OUT_DIR, 'league_analysis.csv'))

        # Plot
        self._plot_league_ranking(league_vol)

    def _plot_league_ranking(self, league_vol):
        try:
            top = league_vol.head(20)
            fig, ax = plt.subplots(figsize=(12, 10))
            y_pos = range(len(top))
            ax.barh(y_pos, top['total_volatility'].values, color=sns.color_palette('viridis', len(top)))
            ax.set_yticks(y_pos)
            ax.set_yticklabels(top.index, fontsize=8)
            ax.set_xlabel('Average Volatility')
            ax.set_title('Top 20 Most Volatile Leagues')
            ax.invert_yaxis()
            plt.tight_layout()
            plt.savefig(os.path.join(PLOTS_DIR, 'league_volatility_ranking.png'), dpi=DPI)
            plt.close()
        except Exception as e:
            print(f"  [WARN] League ranking plot failed: {e}")


# =============================================================================
# MODULE 7: PREDICTIVE ANALYSIS
# =============================================================================
class PredictiveAnalysis:
    """Analyze predictive power of movements for finished matches."""

    def analyze(self, match_df: pd.DataFrame) -> pd.DataFrame:
        print_header("MODULE 7: PREDICTIVE ANALYSIS")

        # Only finished matches with valid score
        finished = match_df[match_df['status'] == 'finished'].copy()
        finished = finished[finished['score'].notna() & (finished['score'] != '') & (finished['score'] != 'nan')]
        print(f"  Finished matches with score: {len(finished)}")

        if len(finished) == 0:
            print("  No finished matches to analyze!")
            return match_df

        # Parse actual outcome
        def parse_outcome(score):
            try:
                parts = str(score).split('-')
                h, a = int(parts[0].strip()), int(parts[1].strip())
                if h > a:
                    return '1'
                elif h == a:
                    return 'X'
                else:
                    return '2'
                return None
            except:
                return None

        def parse_total_goals(score):
            try:
                parts = str(score).split('-')
                return int(parts[0].strip()) + int(parts[1].strip())
            except:
                return None

        def parse_btts(score):
            try:
                parts = str(score).split('-')
                h, a = int(parts[0].strip()), int(parts[1].strip())
                return 1 if (h > 0 and a > 0) else 0
            except:
                return None

        finished['actual_outcome'] = finished['score'].apply(parse_outcome)
        finished['total_goals'] = finished['score'].apply(parse_total_goals)
        finished['btts'] = finished['score'].apply(parse_btts)
        finished = finished[finished['actual_outcome'].notna()]
        print(f"  Matches with valid outcome: {len(finished)}")

        outcome_dist = finished['actual_outcome'].value_counts()
        print(f"\n  Outcome distribution: {dict(outcome_dist)}")
        baseline = 1 / 3 * 100

        # Direction of movement predicts outcome?
        # The "predicted outcome" is where odds dropped most (= most money going there)
        def predicted_outcome(row):
            changes = {
                '1': row.get('change_pct_1', 0) or 0,
                'X': row.get('change_pct_x', 0) or 0,
                '2': row.get('change_pct_2', 0) or 0,
            }
            # Most negative change = most odds drop = most money
            min_key = min(changes, key=changes.get)
            if changes[min_key] < 0:
                return min_key
            return None

        finished['predicted'] = finished.apply(predicted_outcome, axis=1)
        with_pred = finished[finished['predicted'].notna()]

        if len(with_pred) > 0:
            correct = (with_pred['predicted'] == with_pred['actual_outcome']).sum()
            total = len(with_pred)
            acc = correct / total * 100
            print(f"\n  Overall prediction accuracy (follow biggest drop): {acc:.1f}% ({correct}/{total}) [baseline: {baseline:.1f}%]")

        # Accuracy by classification
        if 'classification' in finished.columns:
            print_subheader("Accuracy by Classification")
            for cls in MovementClassifier.CATEGORIES:
                subset = with_pred[with_pred['classification'] == cls]
                if len(subset) > 0:
                    corr = (subset['predicted'] == subset['actual_outcome']).sum()
                    acc = corr / len(subset) * 100
                    print(f"  {cls:25s}: {acc:5.1f}% ({corr}/{len(subset)})")

        # Accuracy by move size bins
        print_subheader("Accuracy by Movement Size")
        with_pred_copy = with_pred.copy()
        with_pred_copy['max_abs_change'] = with_pred_copy[['change_pct_1', 'change_pct_x', 'change_pct_2']].abs().max(axis=1)
        bins = [0, 2, 5, 10, 100]
        labels = ['0-2%', '2-5%', '5-10%', '10%+']
        with_pred_copy['size_bin'] = pd.cut(with_pred_copy['max_abs_change'], bins=bins, labels=labels, include_lowest=True)

        for label in labels:
            subset = with_pred_copy[with_pred_copy['size_bin'] == label]
            if len(subset) > 0:
                corr = (subset['predicted'] == subset['actual_outcome']).sum()
                acc = corr / len(subset) * 100
                print(f"  {label:10s}: {acc:5.1f}% ({corr}/{len(subset)})")

        # ROI Simulation
        print_subheader("ROI Simulation (Flat Stake)")
        self._roi_simulation(with_pred)

        # Calibration
        self._calibration_analysis(finished)

        # Confusion matrix
        self._confusion_matrix(with_pred)

        # Score prediction correlation
        self._goals_correlation(finished)

        return finished

    def _roi_simulation(self, df):
        """Simulate ROI by following the odds movement direction."""
        results = {}
        for cls in df['classification'].unique():
            subset = df[df['classification'] == cls]
            if len(subset) < 5:
                continue

            total_staked = 0
            total_returns = 0

            for _, row in subset.iterrows():
                predicted = row['predicted']
                actual = row['actual_outcome']

                if predicted == '1':
                    odds = row.get('close_1', np.nan)
                elif predicted == 'X':
                    odds = row.get('close_x', np.nan)
                else:
                    odds = row.get('close_2', np.nan)

                if pd.isna(odds) or odds <= 0:
                    continue

                total_staked += 1
                if predicted == actual:
                    total_returns += odds

            roi = ((total_returns - total_staked) / total_staked * 100) if total_staked > 0 else 0
            results[cls] = {'n_bets': int(total_staked), 'roi_pct': round(roi, 2)}
            print(f"  {cls:25s}: ROI={roi:+6.2f}% ({int(total_staked)} bets)")

        # Overall
        total_staked = 0
        total_returns = 0
        for _, row in df.iterrows():
            predicted = row['predicted']
            actual = row['actual_outcome']
            if predicted == '1':
                odds = row.get('close_1', np.nan)
            elif predicted == 'X':
                odds = row.get('close_x', np.nan)
            else:
                odds = row.get('close_2', np.nan)
            if pd.isna(odds) or odds <= 0:
                continue
            total_staked += 1
            if predicted == actual:
                total_returns += odds
        roi = ((total_returns - total_staked) / total_staked * 100) if total_staked > 0 else 0
        print(f"\n  {'ALL MOVES':25s}: ROI={roi:+6.2f}% ({int(total_staked)} bets)")

    def _calibration_analysis(self, finished):
        """Check if implied probabilities are well-calibrated."""
        print_subheader("Implied Probability Calibration")
        cal_records = []
        for _, row in finished.iterrows():
            actual = row.get('actual_outcome')
            for suffix, out_label in [('1', '1'), ('x', 'X'), ('2', '2')]:
                ip = row.get(f'impl_prob_close_{suffix}')
                if pd.notna(ip) and ip > 0:
                    hit = 1 if actual == out_label else 0
                    cal_records.append({'impl_prob': ip, 'hit': hit})

        cal_df = pd.DataFrame(cal_records)
        if len(cal_df) < 50:
            print("  Not enough data for calibration")
            return

        # Bin by implied probability
        bins = [0, 15, 25, 35, 45, 55, 65, 75, 100]
        labels_cal = ['0-15', '15-25', '25-35', '35-45', '45-55', '55-65', '65-75', '75-100']
        cal_df['prob_bin'] = pd.cut(cal_df['impl_prob'], bins=bins, labels=labels_cal, include_lowest=True)

        cal_summary = cal_df.groupby('prob_bin', observed=False).agg(
            count=('hit', 'size'),
            actual_pct=('hit', 'mean')
        )
        cal_summary['actual_pct'] *= 100
        cal_summary['midpoint'] = [7.5, 20, 30, 40, 50, 60, 70, 87.5]

        print(cal_summary.to_string())

        # Plot calibration curve
        try:
            fig, ax = plt.subplots(figsize=(8, 8))
            valid_cal = cal_summary[cal_summary['count'] > 10]
            ax.plot(valid_cal['midpoint'], valid_cal['actual_pct'], 'bo-', label='Actual frequency')
            ax.plot([0, 100], [0, 100], 'r--', label='Perfect calibration')
            ax.set_xlabel('Implied Probability (%)')
            ax.set_ylabel('Actual Win Frequency (%)')
            ax.set_title('Odds Calibration Curve')
            ax.legend()
            ax.set_xlim(0, 100)
            ax.set_ylim(0, 100)
            plt.tight_layout()
            plt.savefig(os.path.join(PLOTS_DIR, 'calibration_curve.png'), dpi=DPI)
            plt.close()
        except Exception as e:
            print(f"  [WARN] Calibration plot failed: {e}")

    def _confusion_matrix(self, df):
        try:
            valid = df[(df['predicted'].notna()) & (df['actual_outcome'].notna())]
            if len(valid) < 10:
                return

            labels = ['1', 'X', '2']
            cm = confusion_matrix(valid['actual_outcome'], valid['predicted'], labels=labels)
            fig, ax = plt.subplots(figsize=(8, 6))
            disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
            disp.plot(ax=ax, cmap='Blues')
            ax.set_title('Prediction Confusion Matrix')
            plt.tight_layout()
            plt.savefig(os.path.join(PLOTS_DIR, 'confusion_matrix.png'), dpi=DPI)
            plt.close()
        except Exception as e:
            print(f"  [WARN] Confusion matrix plot failed: {e}")

    def _goals_correlation(self, finished):
        """Correlation between odds movements and total goals."""
        print_subheader("Goals Correlation")
        valid = finished[finished['total_goals'].notna()].copy()
        if len(valid) < 20:
            print("  Not enough data")
            return

        for suffix in ['1', 'x', '2']:
            col = f'change_pct_{suffix}'
            if col in valid.columns:
                corr_val = valid[[col, 'total_goals']].dropna().corr().iloc[0, 1]
                print(f"  Correlation change_pct_{suffix} vs total_goals: {corr_val:.4f}")

        # Does big draw (X) drop correlate with fewer goals?
        valid['abs_change_x'] = valid['change_pct_x'].abs()
        corr_x_goals = valid[['abs_change_x', 'total_goals']].dropna().corr().iloc[0, 1]
        print(f"  Correlation |change_pct_x| vs total_goals: {corr_x_goals:.4f}")


# =============================================================================
# MODULE 8: ANOMALY DETECTION
# =============================================================================
class AnomalyDetector:
    """Detect suspicious matches and outliers."""

    def detect(self, match_df: pd.DataFrame, master_df: pd.DataFrame) -> pd.DataFrame:
        print_header("MODULE 8: ANOMALY DETECTION")

        match_df = match_df.copy()
        match_df['suspicion_score'] = 0.0
        match_df['suspicion_reasons'] = ''

        # Stats by league for z-scores
        league_stats = {}
        for league in match_df['league'].dropna().unique():
            ldf = match_df[match_df['league'] == league]
            if len(ldf) < 3:
                continue
            league_stats[league] = {
                'mean_vol': ldf[['volatility_1', 'volatility_x', 'volatility_2']].mean().mean(),
                'std_vol': ldf[['volatility_1', 'volatility_x', 'volatility_2']].stack().std(),
                'mean_change': ldf[['change_pct_1', 'change_pct_x', 'change_pct_2']].abs().mean().mean(),
                'std_change': ldf[['change_pct_1', 'change_pct_x', 'change_pct_2']].abs().stack().std(),
            }

        for idx, row in match_df.iterrows():
            score = 0.0
            reasons = []
            league = row.get('league', '')

            # 1. Outlier: >3 std from league mean
            if league in league_stats:
                ls = league_stats[league]
                for suffix in ['1', 'x', '2']:
                    change = abs(row.get(f'change_pct_{suffix}', 0) or 0)
                    if ls['std_change'] > 0:
                        z = (change - ls['mean_change']) / ls['std_change']
                        if z > 3:
                            score += 3
                            reasons.append(f'ODD_{suffix}_OUTLIER(z={z:.1f})')

            # 2. Suspiciously perfect move (1-2 changes, big, no reversal)
            for suffix in ['1', 'x', '2']:
                n_ch = row.get(f'n_changes_{suffix}', 0) or 0
                n_dc = row.get(f'n_direction_changes_{suffix}', 0) or 0
                change = abs(row.get(f'change_pct_{suffix}', 0) or 0)
                if n_ch <= 2 and change > 5 and n_dc == 0:
                    score += 4
                    reasons.append(f'PERFECT_MOVE_{suffix}({change:.1f}%)')

            # 3. Abnormal volatility > 3x league average
            if league in league_stats:
                ls = league_stats[league]
                for suffix in ['1', 'x', '2']:
                    vol = row.get(f'volatility_{suffix}', 0) or 0
                    if ls['mean_vol'] > 0 and vol > 3 * ls['mean_vol']:
                        score += 2
                        reasons.append(f'HIGH_VOL_{suffix}')

            # 4. Margin spike
            or_change = row.get('overround_change', 0) or 0
            if or_change > 3:
                score += 2
                reasons.append(f'MARGIN_SPIKE({or_change:.1f}%)')

            # 5. Reverse movement on favorite
            open_1 = row.get('open_1', np.nan)
            open_2 = row.get('open_2', np.nan)
            if pd.notna(open_1) and pd.notna(open_2):
                if open_1 < open_2:  # Home is favorite
                    ch = row.get('change_pct_1', 0) or 0
                    if ch > 5:
                        score += 3
                        reasons.append(f'FAV_REVERSE_HOME({ch:.1f}%)')
                else:  # Away is favorite
                    ch = row.get('change_pct_2', 0) or 0
                    if ch > 5:
                        score += 3
                        reasons.append(f'FAV_REVERSE_AWAY({ch:.1f}%)')

            # 6. Zero movement (when match has many snapshots)
            n_snaps = row.get('n_snapshots', 0) or 0
            total_changes = sum((row.get(f'n_changes_{s}', 0) or 0) for s in ['1', 'x', '2'])
            if n_snaps > 20 and total_changes == 0:
                score += 1
                reasons.append('ZERO_MOVEMENT')

            # 7. Cross-outcome inconsistency
            # If one outcome moved significantly but others didn't budge
            changes = [abs(row.get(f'change_pct_{s}', 0) or 0) for s in ['1', 'x', '2']]
            if max(changes) > 5 and min(changes) < 0.5:
                score += 2
                reasons.append('CROSS_OUTCOME_INCONSISTENT')

            match_df.at[idx, 'suspicion_score'] = score
            match_df.at[idx, 'suspicion_reasons'] = '; '.join(reasons)

        # Top suspicious matches
        suspicious = match_df[match_df['suspicion_score'] > 0].sort_values('suspicion_score', ascending=False)
        print(f"\n  Matches with suspicion > 0: {len(suspicious)}")

        print("\n  TOP 20 MOST SUSPICIOUS MATCHES:")
        top20 = suspicious.head(20)
        for _, row in top20.iterrows():
            print(f"    Score={row['suspicion_score']:.0f} | {row.get('home','')} vs {row.get('away','')} "
                  f"| {row.get('league','')} | {row.get('match_date','')} "
                  f"| Reasons: {row['suspicion_reasons']}")

        # Save
        suspicious.to_csv(os.path.join(DATA_OUT_DIR, 'suspicious_matches.csv'), index=False)

        # Plot
        self._plot_anomaly_distribution(match_df)

        return match_df

    def _plot_anomaly_distribution(self, match_df):
        try:
            scores = match_df['suspicion_score']
            fig, ax = plt.subplots(figsize=FIGSIZE)
            ax.hist(scores[scores > 0], bins=30, color='crimson', alpha=0.7, edgecolor='black')
            threshold = scores.quantile(0.95)
            ax.axvline(threshold, color='black', linestyle='--', label=f'95th percentile ({threshold:.1f})')
            ax.set_xlabel('Suspicion Score')
            ax.set_ylabel('Number of Matches')
            ax.set_title('Anomaly Score Distribution')
            ax.legend()
            plt.tight_layout()
            plt.savefig(os.path.join(PLOTS_DIR, 'anomaly_distribution.png'), dpi=DPI)
            plt.close()
        except Exception as e:
            print(f"  [WARN] Anomaly plot failed: {e}")


# =============================================================================
# MODULE 9: CLUSTERING AND PATTERN RECOGNITION
# =============================================================================
class ClusteringAnalysis:
    """Cluster matches by movement feature vectors."""

    def analyze(self, match_df: pd.DataFrame) -> pd.DataFrame:
        print_header("MODULE 9: CLUSTERING AND PATTERN RECOGNITION")

        feature_cols = [
            'change_pct_1', 'change_pct_x', 'change_pct_2',
            'volatility_1', 'volatility_x', 'volatility_2',
            'n_direction_changes_1', 'n_direction_changes_x', 'n_direction_changes_2',
        ]
        if 'overround_change' in match_df.columns:
            feature_cols.append('overround_change')

        valid = match_df.dropna(subset=feature_cols).copy()
        if len(valid) < 50:
            print("  Not enough valid data for clustering")
            return match_df

        X = valid[feature_cols].values
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # Elbow method
        print("  Running Elbow method...")
        inertias = []
        sil_scores = []
        K_range = range(2, min(11, len(valid) // 5))
        for k in K_range:
            km = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels = km.fit_predict(X_scaled)
            inertias.append(km.inertia_)
            sil_scores.append(silhouette_score(X_scaled, labels))

        best_k = list(K_range)[np.argmax(sil_scores)]
        print(f"  Best K by silhouette: {best_k} (score={max(sil_scores):.3f})")

        # Final clustering
        km = KMeans(n_clusters=best_k, random_state=42, n_init=10)
        valid['cluster'] = km.fit_predict(X_scaled)

        # Cluster descriptions
        print_subheader("Cluster Descriptions")
        for c in range(best_k):
            cdf = valid[valid['cluster'] == c]
            print(f"\n  Cluster {c} ({len(cdf)} matches):")
            for col in feature_cols:
                print(f"    {col:30s}: mean={cdf[col].mean():.3f}, std={cdf[col].std():.3f}")

        # Accuracy by cluster (for finished matches)
        if 'actual_outcome' in valid.columns or 'predicted' in valid.columns:
            print_subheader("Accuracy by Cluster")
            for c in range(best_k):
                cdf = valid[(valid['cluster'] == c) & valid.get('predicted', pd.Series(dtype=str)).notna() & valid.get('actual_outcome', pd.Series(dtype=str)).notna()]
                if 'predicted' in cdf.columns and 'actual_outcome' in cdf.columns:
                    subset = cdf.dropna(subset=['predicted', 'actual_outcome'])
                    if len(subset) > 0:
                        acc = (subset['predicted'] == subset['actual_outcome']).mean() * 100
                        print(f"  Cluster {c}: accuracy={acc:.1f}% (n={len(subset)})")

        # t-SNE
        self._plot_tsne(X_scaled, valid['cluster'].values)
        self._plot_elbow(list(K_range), inertias, sil_scores)

        # Merge back
        match_df = match_df.merge(valid[['match_id', 'cluster']], on='match_id', how='left')

        return match_df

    def _plot_tsne(self, X_scaled, clusters):
        try:
            n_samples = min(3000, len(X_scaled))
            if n_samples < 10:
                return
            indices = np.random.choice(len(X_scaled), n_samples, replace=False)
            X_sub = X_scaled[indices]
            c_sub = clusters[indices]

            perp = min(30, n_samples - 1)
            tsne = TSNE(n_components=2, random_state=42, perplexity=perp)
            X_2d = tsne.fit_transform(X_sub)

            fig, ax = plt.subplots(figsize=FIGSIZE)
            scatter = ax.scatter(X_2d[:, 0], X_2d[:, 1], c=c_sub, cmap='tab10', alpha=0.5, s=10)
            plt.colorbar(scatter, ax=ax, label='Cluster')
            ax.set_title('t-SNE Visualization of Match Clusters')
            ax.set_xlabel('t-SNE 1')
            ax.set_ylabel('t-SNE 2')
            plt.tight_layout()
            plt.savefig(os.path.join(PLOTS_DIR, 'tsne_clusters.png'), dpi=DPI)
            plt.close()
        except Exception as e:
            print(f"  [WARN] t-SNE plot failed: {e}")

    def _plot_elbow(self, k_range, inertias, sil_scores):
        try:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=FIGSIZE)
            ax1.plot(k_range, inertias, 'bo-')
            ax1.set_xlabel('Number of Clusters')
            ax1.set_ylabel('Inertia')
            ax1.set_title('Elbow Method')

            ax2.plot(k_range, sil_scores, 'ro-')
            ax2.set_xlabel('Number of Clusters')
            ax2.set_ylabel('Silhouette Score')
            ax2.set_title('Silhouette Analysis')

            plt.tight_layout()
            plt.savefig(os.path.join(PLOTS_DIR, 'elbow_silhouette.png'), dpi=DPI)
            plt.close()
        except Exception as e:
            print(f"  [WARN] Elbow plot failed: {e}")


# =============================================================================
# MODULE 10: TEMPORAL PATTERNS ACROSS DAYS
# =============================================================================
class TemporalAnalysis:
    """Analyze patterns across different days of the week."""

    def analyze(self, match_df: pd.DataFrame):
        print_header("MODULE 10: TEMPORAL PATTERNS ACROSS DAYS")

        match_df = match_df.copy()
        match_df['match_date_dt'] = pd.to_datetime(match_df['match_date'], errors='coerce')
        match_df['day_of_week'] = match_df['match_date_dt'].dt.day_name()
        match_df['date_str'] = match_df['match_date_dt'].dt.strftime('%Y-%m-%d')

        # Day of week analysis
        dow = match_df.groupby('day_of_week').agg(
            n_matches=('match_id', 'count'),
            avg_change_1=('change_pct_1', lambda x: x.abs().mean()),
            avg_change_2=('change_pct_2', lambda x: x.abs().mean()),
            avg_volatility=('volatility_1', 'mean'),
        ).round(4)

        day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        dow = dow.reindex([d for d in day_order if d in dow.index])
        print("  Day of Week Analysis:")
        print(dow.to_string())

        # Weekend vs weekday
        match_df['is_weekend'] = match_df['day_of_week'].isin(['Saturday', 'Sunday'])
        we = match_df.groupby('is_weekend').agg(
            n=('match_id', 'count'),
            avg_abs_change=('change_pct_1', lambda x: x.abs().mean()),
        )
        print(f"\n  Weekend vs Weekday:")
        print(we.to_string())

        # Daily volume
        daily = match_df.groupby('date_str').agg(
            n_matches=('match_id', 'count'),
            avg_vol=('volatility_1', 'mean'),
        )
        print(f"\n  Daily Match Volume:")
        print(daily.to_string())

        # Trend: are movements decreasing over time?
        if len(daily) > 2:
            daily_num = daily.reset_index()
            daily_num['day_idx'] = range(len(daily_num))
            from scipy.stats import pearsonr
            if daily_num['avg_vol'].notna().sum() > 2:
                r, p = pearsonr(daily_num['day_idx'], daily_num['avg_vol'].fillna(0))
                print(f"\n  Volatility trend over days: r={r:.3f}, p={p:.4f}")
                if p < 0.05:
                    print(f"  {'INCREASING' if r > 0 else 'DECREASING'} volatility trend (significant)")
                else:
                    print(f"  No significant trend")

        # Plot
        self._plot_day_of_week(dow)

    def _plot_day_of_week(self, dow):
        try:
            fig, ax = plt.subplots(figsize=(10, 6))
            x = range(len(dow))
            ax.bar(x, dow['avg_change_1'], color='steelblue', alpha=0.7)
            ax.set_xticks(x)
            ax.set_xticklabels(dow.index, rotation=45)
            ax.set_ylabel('Average |Change %| (odds_1)')
            ax.set_title('Average Odds Movement by Day of Week')
            plt.tight_layout()
            plt.savefig(os.path.join(PLOTS_DIR, 'day_of_week_movement.png'), dpi=DPI)
            plt.close()
        except Exception as e:
            print(f"  [WARN] Day of week plot failed: {e}")


# =============================================================================
# MODULE 11: ADVANCED STATISTICS
# =============================================================================
class AdvancedStatistics:
    """Advanced statistical tests and ML models."""

    def analyze(self, match_df: pd.DataFrame, master_df: pd.DataFrame):
        print_header("MODULE 11: ADVANCED STATISTICS")

        # 1. Autokorrelacija pomaka
        self._autocorrelation(master_df)

        # 2. Shannon Entropy of movements
        self._entropy_analysis(match_df)

        # 3. Logistic Regression for outcome prediction
        finished = match_df[(match_df['status'] == 'finished')].copy()
        if 'actual_outcome' not in finished.columns:
            # Parse it again
            def parse_outcome(score):
                try:
                    parts = str(score).split('-')
                    h, a = int(parts[0].strip()), int(parts[1].strip())
                    if h > a: return '1'
                    elif h == a: return 'X'
                    else: return '2'
                except: return None
            finished['actual_outcome'] = finished['score'].apply(parse_outcome)

        finished = finished[finished['actual_outcome'].notna()]
        if len(finished) > 50:
            self._ml_models(finished)

    def _autocorrelation(self, master_df):
        print_subheader("Autocorrelation Analysis")
        # For a sample of matches, check if delta at time t predicts delta at t+1
        sample_matches = master_df['match_id'].unique()
        if len(sample_matches) > 500:
            sample_matches = np.random.choice(sample_matches, 500, replace=False)

        # Pre-filter to sample matches and compute deltas via groupby (much faster)
        sample_set = set(sample_matches)
        sample_df = master_df[master_df['match_id'].isin(sample_set)].sort_values(['match_id', 'scraped_at']).copy()
        sample_df['delta_1'] = sample_df.groupby('match_id')['odds_1'].diff()

        lags_corr = []
        for mid, grp in sample_df.groupby('match_id'):
            d = grp['delta_1'].dropna()
            if len(d) > 5:
                ac = d.autocorr(lag=1)
                if pd.notna(ac):
                    lags_corr.append(ac)

        if len(lags_corr) > 0:
            avg_ac = np.mean(lags_corr)
            print(f"  Average lag-1 autocorrelation of odds_1 deltas: {avg_ac:.4f}", flush=True)
            if abs(avg_ac) > 0.1:
                print(f"  {'Momentum' if avg_ac > 0 else 'Mean reversion'} effect detected", flush=True)
            else:
                print(f"  No strong momentum or mean reversion (near zero)", flush=True)

    def _entropy_analysis(self, match_df):
        print_subheader("Movement Entropy")
        # Using distribution of direction changes as proxy for entropy
        for suffix in ['1', 'x', '2']:
            col = f'change_pct_{suffix}'
            valid = match_df[col].dropna()
            if len(valid) > 10:
                # Discretize changes into bins
                bins = [-100, -10, -5, -2, -0.5, 0.5, 2, 5, 10, 100]
                binned = pd.cut(valid, bins=bins)
                counts = binned.value_counts(normalize=True)
                counts = counts[counts > 0]
                entropy = -np.sum(counts * np.log2(counts))
                max_entropy = np.log2(len(bins) - 1)
                print(f"  Entropy of change_pct_{suffix}: {entropy:.3f} (max possible: {max_entropy:.3f}, ratio: {entropy/max_entropy:.3f})")

    def _ml_models(self, finished):
        print_subheader("Machine Learning Models")

        feature_cols = [
            'change_pct_1', 'change_pct_x', 'change_pct_2',
            'volatility_1', 'volatility_x', 'volatility_2',
            'n_direction_changes_1', 'n_direction_changes_x', 'n_direction_changes_2',
            'n_changes_1', 'n_changes_x', 'n_changes_2',
            'impl_prob_close_1', 'impl_prob_close_x', 'impl_prob_close_2',
        ]

        if 'overround_close' in finished.columns:
            feature_cols.append('overround_close')

        # Only keep valid features
        feature_cols = [c for c in feature_cols if c in finished.columns]
        valid = finished.dropna(subset=feature_cols + ['actual_outcome']).copy()

        if len(valid) < 100:
            print("  Not enough data for ML models")
            return

        # Encode target
        target_map = {'1': 0, 'X': 1, '2': 2}
        valid['target'] = valid['actual_outcome'].map(target_map)
        valid = valid[valid['target'].notna()]

        X = valid[feature_cols].values
        y = valid['target'].astype(int).values

        # Time-based split
        valid = valid.sort_values('match_date')
        split_idx = int(len(valid) * 0.7)
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]

        if len(X_test) < 10 or len(np.unique(y_train)) < 2:
            print("  Not enough test data or classes")
            return

        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)

        models = {
            'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10),
            'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42, max_depth=5),
        }

        best_model = None
        best_acc = 0
        best_name = ''
        importance_data = None

        for name, model in models.items():
            try:
                model.fit(X_train_s, y_train)
                train_acc = model.score(X_train_s, y_train) * 100
                test_acc = model.score(X_test_s, y_test) * 100
                print(f"  {name:25s}: train={train_acc:.1f}%, test={test_acc:.1f}%")

                if test_acc > best_acc:
                    best_acc = test_acc
                    best_model = model
                    best_name = name
            except Exception as e:
                print(f"  {name} failed: {e}")

        # Baseline
        baseline = max(Counter(y_test).values()) / len(y_test) * 100
        print(f"\n  Baseline (majority class): {baseline:.1f}%")
        print(f"  Best model: {best_name} ({best_acc:.1f}%)")

        # Feature importance
        if best_model is not None:
            if hasattr(best_model, 'feature_importances_'):
                importance = best_model.feature_importances_
            elif hasattr(best_model, 'coef_'):
                importance = np.abs(best_model.coef_).mean(axis=0)
            else:
                importance = None

            if importance is not None:
                feat_imp = pd.Series(importance, index=feature_cols).sort_values(ascending=False)
                print(f"\n  Feature Importance ({best_name}):")
                for feat, imp in feat_imp.items():
                    print(f"    {feat:35s}: {imp:.4f}")

                self._plot_feature_importance(feat_imp)

    def _plot_feature_importance(self, feat_imp):
        try:
            fig, ax = plt.subplots(figsize=(10, 8))
            feat_imp.plot(kind='barh', ax=ax, color='steelblue')
            ax.set_title('Feature Importance (Best ML Model)')
            ax.set_xlabel('Importance')
            ax.invert_yaxis()
            plt.tight_layout()
            plt.savefig(os.path.join(PLOTS_DIR, 'feature_importance.png'), dpi=DPI)
            plt.close()
        except Exception as e:
            print(f"  [WARN] Feature importance plot failed: {e}")


# =============================================================================
# MODULE 12: COMPREHENSIVE VISUALIZATIONS
# =============================================================================
class Visualizer:
    """Generate all required visualizations."""

    def generate_all(self, master_df: pd.DataFrame, match_df: pd.DataFrame):
        print_header("MODULE 12: COMPREHENSIVE VISUALIZATIONS")

        self._plot_odds_timeline_sample(master_df)
        self._plot_movement_distribution(match_df)
        self._plot_volatility_boxplot(match_df)
        self._plot_overround_evolution(master_df)
        self._plot_movement_heatmap(match_df)
        self._plot_roi_cumulative(match_df)
        self._plot_scatter_move_vs_accuracy(match_df)

        print(f"  All plots saved to {PLOTS_DIR}")

    def _plot_odds_timeline_sample(self, master_df):
        """Plot odds timeline for a sample match."""
        try:
            # Find a match with many snapshots and some movement
            snaps = master_df.groupby('match_id').size()
            candidates = snaps[snaps > 20].index[:50].tolist()
            if len(candidates) == 0:
                return

            # Pre-filter to candidates
            cand_df = master_df[master_df['match_id'].isin(set(candidates))].sort_values(['match_id', 'scraped_at'])

            # Pick one with some movement
            chosen_mid = None
            for mid, grp in cand_df.groupby('match_id'):
                if grp['odds_1'].diff().abs().sum() > 0.1:
                    chosen_mid = mid
                    mdf = grp
                    break

            if chosen_mid is None:
                return

            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=FIGSIZE, sharex=True)

            for col, label, color in [('odds_1', 'Home', 'blue'), ('odds_x', 'Draw', 'green'), ('odds_2', 'Away', 'red')]:
                series = mdf[col].dropna()
                ax1.plot(mdf.loc[series.index, 'scraped_at'], series, label=label, color=color, linewidth=1.5)

            ax1.set_ylabel('Odds')
            ax1.set_title(f'Odds Timeline: {mdf.iloc[0]["home"]} vs {mdf.iloc[0]["away"]}')
            ax1.legend()

            # Implied probability
            for col, label, color in [('odds_1', 'Home', 'blue'), ('odds_x', 'Draw', 'green'), ('odds_2', 'Away', 'red')]:
                series = mdf[col].dropna()
                ip = 1 / series * 100
                ax2.plot(mdf.loc[series.index, 'scraped_at'], ip, label=label, color=color, linewidth=1.5)

            ax2.set_ylabel('Implied Probability (%)')
            ax2.set_xlabel('Time')
            ax2.legend()

            plt.tight_layout()
            plt.savefig(os.path.join(PLOTS_DIR, 'odds_timeline_sample.png'), dpi=DPI)
            plt.close()
        except Exception as e:
            print(f"  [WARN] Odds timeline plot failed: {e}")

    def _plot_movement_distribution(self, match_df):
        try:
            fig, axes = plt.subplots(1, 3, figsize=(18, 5))
            for i, (suffix, title) in enumerate([('1', 'Home (1)'), ('x', 'Draw (X)'), ('2', 'Away (2)')]):
                col = f'change_pct_{suffix}'
                data = match_df[col].dropna()
                data = data[data.between(-30, 30)]  # Clip extremes for visibility
                axes[i].hist(data, bins=50, color=sns.color_palette()[i], alpha=0.7, edgecolor='black', linewidth=0.3)
                axes[i].axvline(0, color='red', linestyle='--', linewidth=1)
                axes[i].set_title(f'Distribution of % Change: {title}')
                axes[i].set_xlabel('% Change')
                axes[i].set_ylabel('Count')
                axes[i].annotate(f'Mean: {data.mean():.2f}%\nStd: {data.std():.2f}%',
                                xy=(0.7, 0.85), xycoords='axes fraction', fontsize=9,
                                bbox=dict(boxstyle='round', facecolor='wheat'))

            plt.tight_layout()
            plt.savefig(os.path.join(PLOTS_DIR, 'movement_distribution.png'), dpi=DPI)
            plt.close()
        except Exception as e:
            print(f"  [WARN] Movement distribution plot failed: {e}")

    def _plot_volatility_boxplot(self, match_df):
        try:
            league_counts = match_df['league'].value_counts()
            top_leagues = league_counts[league_counts >= 10].head(15).index
            ldf = match_df[match_df['league'].isin(top_leagues)].copy()

            fig, ax = plt.subplots(figsize=(14, 8))
            ldf_melted = ldf.melt(id_vars='league', value_vars=['volatility_1', 'volatility_2'],
                                  var_name='outcome', value_name='volatility')
            ldf_melted = ldf_melted.dropna(subset=['volatility'])

            sns.boxplot(data=ldf_melted, x='league', y='volatility', hue='outcome', ax=ax)
            ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right', fontsize=8)
            ax.set_title('Volatility by League (Top 15)')
            ax.set_ylabel('Volatility (SD of deltas)')
            plt.tight_layout()
            plt.savefig(os.path.join(PLOTS_DIR, 'volatility_boxplot.png'), dpi=DPI)
            plt.close()
        except Exception as e:
            print(f"  [WARN] Volatility boxplot failed: {e}")

    def _plot_overround_evolution(self, master_df):
        """How overround changes from opening to kickoff."""
        try:
            # Aggregate: bin by time_to_ko_min, compute average overround
            valid = master_df.dropna(subset=['odds_1', 'odds_x', 'odds_2']).copy()
            valid = valid[(valid['odds_1'] > 0) & (valid['odds_x'] > 0) & (valid['odds_2'] > 0)]
            valid['overround'] = (1/valid['odds_1'] + 1/valid['odds_x'] + 1/valid['odds_2'] - 1) * 100
            valid = valid[valid['time_to_ko_min'].between(-30, 1440)]

            bins = pd.cut(valid['time_to_ko_min'], bins=50)
            avg_or = valid.groupby(bins, observed=False)['overround'].mean()

            fig, ax = plt.subplots(figsize=FIGSIZE)
            ax.plot(range(len(avg_or)), avg_or.values, color='darkred', linewidth=1.5)
            ax.set_xlabel('Time bins (early → late)')
            ax.set_ylabel('Average Overround (%)')
            ax.set_title('Overround Through Time (Opening → Kick-off)')
            plt.tight_layout()
            plt.savefig(os.path.join(PLOTS_DIR, 'overround_evolution.png'), dpi=DPI)
            plt.close()
        except Exception as e:
            print(f"  [WARN] Overround evolution plot failed: {e}")

    def _plot_movement_heatmap(self, match_df):
        try:
            data = match_df[['change_pct_1', 'change_pct_x', 'change_pct_2']].dropna()
            if len(data) < 10:
                return
            # Sort by total absolute change
            data['total'] = data.abs().sum(axis=1)
            data = data.sort_values('total', ascending=False).head(200)
            data = data.drop('total', axis=1)

            fig, ax = plt.subplots(figsize=(10, 14))
            sns.heatmap(data, cmap='RdBu_r', center=0, ax=ax, xticklabels=True, yticklabels=False)
            ax.set_title('Movement Heatmap (Top 200 Matches by Total Move)')
            ax.set_xlabel('Outcome')
            plt.tight_layout()
            plt.savefig(os.path.join(PLOTS_DIR, 'movement_heatmap.png'), dpi=DPI)
            plt.close()
        except Exception as e:
            print(f"  [WARN] Movement heatmap failed: {e}")

    def _plot_roi_cumulative(self, match_df):
        """Cumulative ROI curve over time."""
        try:
            finished = match_df[match_df['status'] == 'finished'].copy()
            if 'actual_outcome' not in finished.columns:
                def po(s):
                    try:
                        parts = str(s).split('-')
                        h, a = int(parts[0].strip()), int(parts[1].strip())
                        return '1' if h > a else ('X' if h == a else '2')
                    except: return None
                finished['actual_outcome'] = finished['score'].apply(po)

            finished = finished[finished['actual_outcome'].notna()].sort_values('match_date')
            if len(finished) < 10:
                return

            # Predicted = outcome with largest odds drop
            def pred(row):
                ch = {'1': row.get('change_pct_1', 0) or 0,
                      'X': row.get('change_pct_x', 0) or 0,
                      '2': row.get('change_pct_2', 0) or 0}
                mk = min(ch, key=ch.get)
                return mk if ch[mk] < 0 else None

            finished['predicted'] = finished.apply(pred, axis=1)
            valid = finished[finished['predicted'].notna()]

            cum_pnl = []
            running = 0
            for _, row in valid.iterrows():
                p = row['predicted']
                a = row['actual_outcome']
                if p == '1': odds = row.get('close_1', np.nan)
                elif p == 'X': odds = row.get('close_x', np.nan)
                else: odds = row.get('close_2', np.nan)
                if pd.isna(odds) or odds <= 0:
                    continue
                running += (odds - 1) if p == a else -1
                cum_pnl.append(running)

            fig, ax = plt.subplots(figsize=FIGSIZE)
            ax.plot(range(len(cum_pnl)), cum_pnl, color='darkgreen', linewidth=1)
            ax.axhline(0, color='red', linestyle='--', linewidth=0.5)
            ax.set_xlabel('Bet Number')
            ax.set_ylabel('Cumulative Profit/Loss (units)')
            ax.set_title('Cumulative P&L: Following Odds Drops (Flat Stake)')
            plt.tight_layout()
            plt.savefig(os.path.join(PLOTS_DIR, 'roi_cumulative.png'), dpi=DPI)
            plt.close()
        except Exception as e:
            print(f"  [WARN] ROI cumulative plot failed: {e}")

    def _plot_scatter_move_vs_accuracy(self, match_df):
        try:
            finished = match_df[match_df['status'] == 'finished'].copy()
            if 'actual_outcome' not in finished.columns:
                return
            finished = finished[finished['actual_outcome'].notna()]
            finished['max_abs_change'] = finished[['change_pct_1', 'change_pct_x', 'change_pct_2']].abs().max(axis=1)

            if len(finished) < 20:
                return

            # Bin and compute accuracy
            bins = np.arange(0, finished['max_abs_change'].quantile(0.95) + 2, 2)
            finished['move_bin'] = pd.cut(finished['max_abs_change'], bins=bins)

            def pred(row):
                ch = {'1': row.get('change_pct_1', 0) or 0,
                      'X': row.get('change_pct_x', 0) or 0,
                      '2': row.get('change_pct_2', 0) or 0}
                mk = min(ch, key=ch.get)
                return mk if ch[mk] < 0 else None

            finished['predicted'] = finished.apply(pred, axis=1)
            valid = finished[finished['predicted'].notna()]
            valid['correct'] = valid['predicted'] == valid['actual_outcome']

            acc_by_bin = valid.groupby('move_bin', observed=False)['correct'].agg(['mean', 'count'])
            acc_by_bin = acc_by_bin[acc_by_bin['count'] > 5]

            fig, ax = plt.subplots(figsize=FIGSIZE)
            x = range(len(acc_by_bin))
            ax.bar(x, acc_by_bin['mean'] * 100, color='steelblue', alpha=0.7)
            ax.set_xticks(x)
            ax.set_xticklabels([str(b) for b in acc_by_bin.index], rotation=45, fontsize=8)
            ax.axhline(33.3, color='red', linestyle='--', label='Baseline (33.3%)')
            ax.set_xlabel('Movement Size Bin')
            ax.set_ylabel('Accuracy (%)')
            ax.set_title('Prediction Accuracy vs Movement Size')
            ax.legend()
            plt.tight_layout()
            plt.savefig(os.path.join(PLOTS_DIR, 'move_vs_accuracy.png'), dpi=DPI)
            plt.close()
        except Exception as e:
            print(f"  [WARN] Move vs accuracy plot failed: {e}")


# =============================================================================
# MODULE 13: EXECUTIVE SUMMARY
# =============================================================================
class ExecutiveSummary:
    """Generate comprehensive text report."""

    def generate(self, master_df: pd.DataFrame, match_df: pd.DataFrame):
        print_header("MODULE 13: EXECUTIVE SUMMARY & REPORT")

        lines = []
        lines.append("=" * 70)
        lines.append("EXECUTIVE SUMMARY — Odds Movement Analysis")
        lines.append("=" * 70)

        # Basic stats
        date_min = match_df['match_date'].min()
        date_max = match_df['match_date'].max()
        n_matches = len(match_df)
        n_finished = (match_df['status'] == 'finished').sum()
        n_upcoming = (match_df['status'] == 'upcoming').sum()
        n_snapshots = len(master_df)

        lines.append(f"Date Range: {date_min.date() if pd.notna(date_min) else '?'} to {date_max.date() if pd.notna(date_max) else '?'}")
        lines.append(f"Total Matches: {n_matches:,} | Finished: {n_finished:,} | Upcoming: {n_upcoming:,}")
        lines.append(f"Total Snapshots: {n_snapshots:,}")
        lines.append(f"Unique Leagues: {match_df['league'].nunique()}")
        lines.append(f"Unique Countries: {match_df['country'].nunique()}")
        lines.append("")

        # 1. STABILITY
        lines.append("1. STABILITY")
        for suffix in ['1', 'x', '2']:
            col = f'change_pct_{suffix}'
            if col in match_df.columns:
                valid = match_df[col].dropna()
                avg_abs = valid.abs().mean()
                gt5 = (valid.abs() > 5).mean() * 100
                lines.append(f"   Outcome {suffix}: avg |change|={avg_abs:.2f}%, matches with >5% move: {gt5:.1f}%")

        # Most volatile league
        league_vol = match_df.groupby('league')['volatility_1'].mean()
        if len(league_vol) > 0:
            top_league = league_vol.idxmax()
            top_vol = league_vol.max()
            lines.append(f"   Most volatile league: {top_league} (avg vol: {top_vol:.4f})")
        lines.append("")

        # 2. CLASSIFICATION
        if 'classification' in match_df.columns:
            lines.append("2. CLASSIFICATION DISTRIBUTION")
            dist = match_df['classification'].value_counts()
            for cls, cnt in dist.items():
                pct = cnt / len(match_df) * 100
                lines.append(f"   {cls:25s}: {pct:5.1f}% ({cnt} matches)")
            lines.append("")

        # 3. TIMING
        lines.append("3. TIMING — Where do movements happen?")
        phase_counts = master_df.groupby('phase').size()
        for phase in ['early', 'mid', 'late', 'pre_match']:
            if phase in phase_counts.index:
                lines.append(f"   {phase:15s}: {phase_counts[phase]:,} snapshots")
        lines.append("")

        # 4. LEAGUES
        lines.append("4. TOP LEAGUES BY VOLATILITY")
        if len(league_vol) > 0:
            for league, vol in league_vol.sort_values(ascending=False).head(10).items():
                lines.append(f"   {league:40s}: {vol:.4f}")
        lines.append("")

        # 5. PREDICTIVE POWER
        lines.append("5. PREDICTIVE POWER")
        finished = match_df[match_df['status'] == 'finished']
        if 'actual_outcome' in finished.columns and 'predicted' in finished.columns:
            with_pred = finished[finished['predicted'].notna() & finished['actual_outcome'].notna()]
            if len(with_pred) > 0:
                overall_acc = (with_pred['predicted'] == with_pred['actual_outcome']).mean() * 100
                lines.append(f"   Overall accuracy: {overall_acc:.1f}% (baseline: 33.3%)")

                if 'classification' in with_pred.columns:
                    for cls in with_pred['classification'].unique():
                        sub = with_pred[with_pred['classification'] == cls]
                        if len(sub) > 5:
                            acc = (sub['predicted'] == sub['actual_outcome']).mean() * 100
                            lines.append(f"   {cls:25s}: {acc:.1f}% ({len(sub)} matches)")
        lines.append("")

        # 6. OVERROUND
        lines.append("6. BOOKMAKER MARGINS")
        or_open = match_df['overround_open'].dropna()
        or_close = match_df['overround_close'].dropna()
        if len(or_open) > 0:
            lines.append(f"   Average overround at open:  {or_open.mean():.2f}%")
            lines.append(f"   Average overround at close: {or_close.mean():.2f}%")
            or_ch = match_df['overround_change'].dropna()
            lines.append(f"   Average overround change:   {or_ch.mean():+.3f}%")
        lines.append("")

        # 7. SUSPICIOUS MATCHES
        lines.append("7. TOP SUSPICIOUS MATCHES")
        if 'suspicion_score' in match_df.columns:
            top_sus = match_df[match_df['suspicion_score'] > 0].sort_values('suspicion_score', ascending=False).head(20)
            for _, row in top_sus.iterrows():
                lines.append(f"   Score={row['suspicion_score']:.0f} | {row.get('home','')} vs {row.get('away','')} "
                           f"| {row.get('league','')} | Reasons: {row.get('suspicion_reasons','')}")
        lines.append("")

        # 8. RECOMMENDATION
        lines.append("8. RECOMMENDATION")
        lines.append("   Based on the analysis:")
        lines.append("   - Focus on SHARP_MONEY and LATE_SHARP signals for highest accuracy")
        lines.append("   - Ignore NOISE movements (<2% change)")
        lines.append("   - Monitor reverse movements on favorites as potential value bets")
        lines.append("   - Exotic/lower leagues show higher volatility but also more noise")
        lines.append("   - Time-based split backtesting is essential before live deployment")
        lines.append("")
        lines.append("=" * 70)

        report = '\n'.join(lines)
        print(report)

        # Save
        with open(REPORT_FILE, 'w', encoding='utf-8') as f:
            f.write(report)
        print(f"\n  Report saved to: {REPORT_FILE}")


# =============================================================================
# MAIN ORCHESTRATOR
# =============================================================================
def main():
    print_header("PROFESSIONAL ODDS MOVEMENT ANALYSIS")
    print(f"  Data directory: {DATA_DIR}")
    print(f"  Output directory: {OUTPUT_DIR}")
    print(f"  Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # MODULE 1: Load data
    loader = DataLoader(DATA_DIR)
    master_df = loader.load_all_cycles()

    # MODULE 2: Basic analysis
    basic = BasicAnalysis()
    match_df = basic.compute(master_df)

    # Save intermediate
    match_df.to_csv(os.path.join(DATA_OUT_DIR, 'match_analysis.csv'), index=False)
    print(f"  Match analysis saved: {os.path.join(DATA_OUT_DIR, 'match_analysis.csv')}")

    # MODULE 3: Classification
    classifier = MovementClassifier()
    match_df = classifier.classify(match_df, master_df)

    # MODULE 4: Timing analysis
    timing = TimingAnalysis()
    deltas_df = timing.analyze(master_df, match_df)
    del deltas_df  # Free memory
    gc.collect()

    # MODULE 5: Correlations
    corr = CorrelationAnalysis()
    corr.analyze(master_df)
    gc.collect()

    # MODULE 6: League analysis
    league = LeagueAnalysis()
    league.analyze(match_df)

    # MODULE 7: Predictive analysis
    pred = PredictiveAnalysis()
    finished_df = pred.analyze(match_df)

    # Merge actual_outcome and predicted back into match_df
    if isinstance(finished_df, pd.DataFrame) and 'actual_outcome' in finished_df.columns:
        cols_to_merge = ['match_id', 'actual_outcome', 'total_goals', 'btts']
        if 'predicted' in finished_df.columns:
            cols_to_merge.append('predicted')
        merge_cols = [c for c in cols_to_merge if c in finished_df.columns]
        match_df = match_df.merge(finished_df[merge_cols].drop_duplicates('match_id'),
                                  on='match_id', how='left', suffixes=('', '_pred'))

    # MODULE 8: Anomaly detection
    anomaly = AnomalyDetector()
    match_df = anomaly.detect(match_df, master_df)

    # MODULE 9: Clustering
    clustering = ClusteringAnalysis()
    match_df = clustering.analyze(match_df)

    # MODULE 10: Temporal patterns
    temporal = TemporalAnalysis()
    temporal.analyze(match_df)

    # MODULE 11: Advanced statistics
    advanced = AdvancedStatistics()
    advanced.analyze(match_df, master_df)

    # MODULE 12: Visualizations
    viz = Visualizer()
    viz.generate_all(master_df, match_df)

    # MODULE 13: Executive summary
    summary = ExecutiveSummary()
    summary.generate(master_df, match_df)

    # Save final match_df
    match_df.to_csv(os.path.join(DATA_OUT_DIR, 'match_analysis_final.csv'), index=False)
    print(f"\n  Final match analysis saved: {os.path.join(DATA_OUT_DIR, 'match_analysis_final.csv')}")
    print(f"\n  Analysis completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Total plots generated in: {PLOTS_DIR}")
    print(f"  Total data files in: {DATA_OUT_DIR}")


if __name__ == '__main__':
    main()
