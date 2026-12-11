#!/usr/bin/env python3
"""
Run repeated-measures ANOVA comparing PlanAndSolveCoT against other methods
using the 50-run mean annualized returns data files in analysis_ttest_plan_compare.

Outputs:
- repeated_measures_anova_results.csv
- pairwise_paired_ttests_bonferroni.csv

Usage:
    python analysis_ttest_plan_compare/anova_plan_and_solve_vs_others.py
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.anova import AnovaRM
from statsmodels.stats.multitest import multipletests


def load_data(pattern: str) -> pd.DataFrame:
    """Load paired result CSVs and merge into a single DataFrame."""
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f'No files found matching pattern: {pattern}')

    df = pd.read_csv(files[0])
    for file_path in files[1:]:
        other = pd.read_csv(file_path)
        if 'PlanAndSolveCoT' in other.columns:
            other = other.drop(columns=['PlanAndSolveCoT'])
        df = df.merge(other, on='exp')

    return df


def run_repeated_measures_anova(df: pd.DataFrame) -> pd.DataFrame:
    """Perform repeated-measures ANOVA on the merged dataset."""
    long = df.melt(id_vars=['exp'], var_name='method', value_name='value')
    aov = AnovaRM(long, 'value', 'exp', within=['method']).fit()
    summary = aov.summary().tables[0]
    return summary


def run_pairwise_tests(df: pd.DataFrame) -> pd.DataFrame:
    """Perform pairwise paired t-tests across all methods with Bonferroni correction."""
    methods = [c for c in df.columns if c != 'exp']
    rows = []

    pvals = []
    comparisons = []
    tstats = []

    for i in range(len(methods)):
        for j in range(i + 1, len(methods)):
            m1 = methods[i]
            m2 = methods[j]
            x1 = df[m1].to_numpy(dtype=float)
            x2 = df[m2].to_numpy(dtype=float)
            mask = ~np.isnan(x1) & ~np.isnan(x2)
            t_stat, p_value = stats.ttest_rel(x1[mask], x2[mask])
            comparisons.append((m1, m2))
            pvals.append(p_value)
            tstats.append(t_stat)

    reject, p_adj, _, _ = multipletests(pvals, method='bonferroni')

    for (m1, m2), t_stat, p_value, padj, rej in zip(comparisons, tstats, pvals, p_adj, reject):
        rows.append(
            {
                'method1': m1,
                'method2': m2,
                't_stat': t_stat,
                'p_value': p_value,
                'p_adj_bonferroni': padj,
                'significant': bool(rej),
            }
        )

    return pd.DataFrame(rows)


def print_group_means(df: pd.DataFrame) -> None:
    """Print the average annualized return for each method."""
    means = df.drop(columns=['exp']).mean()
    print('\nGroup means (50 runs)')
    print(means.to_string())


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Run repeated-measures ANOVA for PlanAndSolveCoT vs other methods.'
    )
    parser.add_argument(
        '--data-dir',
        default='analysis_ttest_plan_compare',
        help='Directory containing paired CSV files',
    )
    parser.add_argument(
        '--pattern',
        default='paired_50runs_30tvs_mean_PlanAndSolveCoT_vs_*.csv',
        help='Glob pattern for paired CSV files',
    )
    parser.add_argument(
        '--output-dir',
        default='analysis_ttest_plan_compare',
        help='Directory to write results to',
    )

    args = parser.parse_args()
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pattern = str(data_dir / args.pattern)
    print(f'Loading files from: {pattern}')
    df = load_data(pattern)
    print(f'Loaded {len(df)} rows and {len(df.columns) - 1} methods.')

    print_group_means(df)

    print('\nRunning repeated-measures ANOVA...')
    anova_table = run_repeated_measures_anova(df)
    print(anova_table)

    anova_path = output_dir / 'repeated_measures_anova_results_50runs.csv'
    anova_table.to_csv(anova_path, index=False)
    print(f'ANOVA results saved to: {anova_path}')

    print('\nRunning pairwise paired t-tests with Bonferroni correction...')
    pairwise_df = run_pairwise_tests(df)
    pairwise_path = output_dir / 'pairwise_paired_ttests_bonferroni_50runs.csv'
    pairwise_df.to_csv(pairwise_path, index=False)
    print(pairwise_df.to_string(index=False))
    print(f'Pairwise results saved to: {pairwise_path}')


if __name__ == '__main__':
    main()
