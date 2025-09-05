from __future__ import annotations
import argparse
import sys
import math
from typing import Tuple, Dict, Optional

import numpy as np
import pandas as pd
from scipy import stats

# Optional import. statsmodels gives better power/sample-size helpers.
try:
    from statsmodels.stats.power import NormalIndPower, tt_ind_solve_power
    from statsmodels.stats.proportion import proportion_effectsize
    STATSMODELS_AVAILABLE = True
except Exception:
    STATSMODELS_AVAILABLE = False


def load_csv(path: str) -> pd.DataFrame:
    """Load CSV into a DataFrame.

    This is intentionally minimal: it assumes the user will provide a clean CSV.
    """
    return pd.read_csv(path)


# ------------------------------- Aggregated proportion helpers -------------------------------

def uplift_and_rate(conv_a: int, imp_a: int, conv_b: int, imp_b: int) -> Dict[str, float]:
    """Return conversion rates and absolute/relative uplift (B vs A).

    Args:
        conv_a, imp_a: conversions and impressions for control (A)
        conv_b, imp_b: conversions and impressions for treatment (B)
    """
    rate_a = conv_a / imp_a if imp_a else 0.0
    rate_b = conv_b / imp_b if imp_b else 0.0
    abs_uplift = rate_b - rate_a
    rel_uplift = (abs_uplift / rate_a) if rate_a else float('inf')
    return {
        'rate_a': rate_a,
        'rate_b': rate_b,
        'abs_uplift': abs_uplift,
        'rel_uplift': rel_uplift,
    }


def two_sample_proportion_ztest(conv_a: int, imp_a: int, conv_b: int, imp_b: int) -> Dict[str, float]:
    """Perform two-sample z-test for proportions (large-sample approx).

    Returns z-statistic, p-value (two-tailed), and pooled rate.
    """
    p1 = conv_a / imp_a
    p2 = conv_b / imp_b
    pooled = (conv_a + conv_b) / (imp_a + imp_b)
    se = math.sqrt(pooled * (1 - pooled) * (1 / imp_a + 1 / imp_b))
    if se == 0:
        z = 0.0
        p = 1.0
    else:
        z = (p2 - p1) / se
        p = 2 * (1 - stats.norm.cdf(abs(z)))
    return {'z_stat': z, 'p_value': p, 'pooled_rate': pooled}


def sample_size_for_proportions(p1: float, p2: float, alpha: float = 0.05, power: float = 0.8) -> Tuple[int, int]:
    """Estimate required sample sizes per group for detecting difference between p1 and p2.

    Uses statsmodels if available, otherwise uses normal approximation.
    Returns (n_per_group_control, n_per_group_treatment)
    """
    if STATSMODELS_AVAILABLE:
        # effect size = Cohen's h for proportions computed by statsmodels helper
        effect = proportion_effectsize(p1, p2)
        analysis = NormalIndPower()
        n = analysis.solve_power(effect_size=effect, power=power, alpha=alpha, ratio=1.0, alternative='two-sided')
        return (math.ceil(n), math.ceil(n))

    # Fallback: use normal approximation with pooled variance
    z_alpha = stats.norm.ppf(1 - alpha / 2)
    z_beta = stats.norm.ppf(power)
    pooled_var = p1 * (1 - p1) + p2 * (1 - p2)
    if (p2 - p1) == 0:
        return (0, 0)
    n = ((z_alpha + z_beta) ** 2 * pooled_var) / ((p2 - p1) ** 2)
    return (math.ceil(n / 2), math.ceil(n / 2))


# ------------------------------- Per-user mean test helpers -------------------------------

def two_sample_ttest(sample_a: np.ndarray, sample_b: np.ndarray, equal_var: bool = False) -> Dict[str, float]:
    """Welch or pooled two-sample t-test using scipy.

    Returns t-stat, p-value, means and standard errors.
    """
    t_stat, p_value = stats.ttest_ind(sample_b, sample_a, equal_var=equal_var, nan_policy='omit')
    mean_a = np.nanmean(sample_a)
    mean_b = np.nanmean(sample_b)
    se_a = stats.sem(sample_a, nan_policy='omit')
    se_b = stats.sem(sample_b, nan_policy='omit')
    return {
        't_stat': t_stat,
        'p_value': p_value,
        'mean_a': mean_a,
        'mean_b': mean_b,
        'se_a': se_a,
        'se_b': se_b,
    }


def sample_size_for_means(d: float, alpha: float = 0.05, power: float = 0.8, sd: float = 1.0) -> int:
    """Estimate sample size per group for two-sample t-test given Cohen's d and sd.

    If statsmodels is available, use its solver; otherwise approximate with normal theory.
    Returns n per group.
    """
    if STATSMODELS_AVAILABLE:
        n = tt_ind_solve_power(effect_size=d, alpha=alpha, power=power, alternative='two-sided')
        return math.ceil(n)

    # Approximate: convert d (Cohen's d) to delta = d*sd; use z-based formula
    z_alpha = stats.norm.ppf(1 - alpha / 2)
    z_beta = stats.norm.ppf(power)
    if d == 0:
        return 0
    n = 2 * ((z_alpha + z_beta) * sd / d) ** 2
    return math.ceil(n)


# ------------------------------- Utilities & CLI handlers -------------------------------

def parse_args(argv=None):
    p = argparse.ArgumentParser(description='A/B testing toolkit (proportions and means)')
    p.add_argument('--file', required=True, help='Path to CSV file')
    p.add_argument('--mode', choices=['proportion', 'mean'], required=True, help='Type of test')
    p.add_argument('--variant_col', default='variant', help='Column name holding variant labels')

    # Aggregated mode
    p.add_argument('--conv_col', help='(aggregated) conversions column name')
    p.add_argument('--imp_col', help='(aggregated) impressions column name')

    # Per-user mode
    p.add_argument('--outcome_col', help='(per-user) numeric outcome column name')
    p.add_argument('--id_col', default=None, help='optional user id column')

    # Common
    p.add_argument('--alpha', type=float, default=0.05)
    p.add_argument('--power', type=float, default=0.8)
    p.add_argument('--control', default=None, help='Name of the control variant; defaults to the first encountered')
    return p.parse_args(argv)


def run_proportion_mode(df: pd.DataFrame, args) -> None:
    # Expect either aggregated or per-user with binary outcome
    if args.conv_col and args.imp_col:
        # Aggregated
        agg = df.groupby(args.variant_col).agg({args.conv_col: 'sum', args.imp_col: 'sum'})
        if args.control:
            control_label = args.control
        else:
            control_label = agg.index[0]
        if len(agg) != 2:
            print('Warning: this script expects exactly two variants (control & treatment). Found:', len(agg))
        # pick first two labels
        labels = list(agg.index)[:2]
        a, b = labels[0], labels[1]
        conv_a, imp_a = int(agg.loc[a, args.conv_col]), int(agg.loc[a, args.imp_col])
        conv_b, imp_b = int(agg.loc[b, args.conv_col]), int(agg.loc[b, args.imp_col])
        print(f'Control: {a}  conversions={conv_a} impressions={imp_a}')
        print(f'Treatment: {b}  conversions={conv_b} impressions={imp_b}')
        print('\nRates & uplift:')
        print(uplift_and_rate(conv_a, imp_a, conv_b, imp_b))
        print('\nZ-test:')
        print(two_sample_proportion_ztest(conv_a, imp_a, conv_b, imp_b))
        # sample size suggestion
        p1 = conv_a / imp_a
        p2 = conv_b / imp_b
        print('\nSample size suggestion (per group):')
        print(sample_size_for_proportions(p1, p2, alpha=args.alpha, power=args.power))
    else:
        # Per-user binary outcome
        if args.outcome_col is None:
            raise SystemExit('For per-user proportion tests, pass --outcome_col with binary 0/1 values')
        groups = df.groupby(args.variant_col)[args.outcome_col].agg(['sum', 'count'])
        labels = list(groups.index)[:2]
        a, b = labels[0], labels[1]
        conv_a, imp_a = int(groups.loc[a, 'sum']), int(groups.loc[a, 'count'])
        conv_b, imp_b = int(groups.loc[b, 'sum']), int(groups.loc[b, 'count'])
        print('Derived aggregated counts from per-user data:')
        print('\nRates & uplift:')
        print(uplift_and_rate(conv_a, imp_a, conv_b, imp_b))
        print('\nZ-test:')
        print(two_sample_proportion_ztest(conv_a, imp_a, conv_b, imp_b))


def run_mean_mode(df: pd.DataFrame, args) -> None:
    if args.outcome_col is None:
        raise SystemExit('For mean tests, pass --outcome_col')
    groups = df.groupby(args.variant_col)[args.outcome_col]
    labels = list(groups.groups.keys())[:2]
    a, b = labels[0], labels[1]
    sample_a = groups.get_group(a).dropna().values
    sample_b = groups.get_group(b).dropna().values
    print(f'Control: {a} N={len(sample_a)} mean={np.nanmean(sample_a):.4f} sd={np.nanstd(sample_a, ddof=1):.4f}')
    print(f'Treatment: {b} N={len(sample_b)} mean={np.nanmean(sample_b):.4f} sd={np.nanstd(sample_b, ddof=1):.4f}')
    print('\nT-test (Welch):')
    print(two_sample_ttest(sample_a, sample_b, equal_var=False))
    # Cohen d
    mean_a, mean_b = np.nanmean(sample_a), np.nanmean(sample_b)
    pooled_sd = math.sqrt(((len(sample_a)-1)*np.nanvar(sample_a, ddof=1) + (len(sample_b)-1)*np.nanvar(sample_b, ddof=1)) / max(len(sample_a)+len(sample_b)-2, 1))
    d = (mean_b - mean_a) / pooled_sd if pooled_sd > 0 else 0.0
    print(f'Estimated Cohen\'s d = {d:.4f}')
    print('\nSample size suggestion (per group):')
    print(sample_size_for_means(d, alpha=args.alpha, power=args.power, sd=pooled_sd))


def main(argv=None):
    args = parse_args(argv)
    df = load_csv(args.file)
    if args.mode == 'proportion':
        run_proportion_mode(df, args)
    elif args.mode == 'mean':
        run_mean_mode(df, args)
    else:
        raise SystemExit('unknown mode')


if __name__ == '__main__':
    main()
