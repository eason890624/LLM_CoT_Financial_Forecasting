#!/usr/bin/env python3
"""
Generate paired returns CSVs for 50 runs × 31 TVs, then run repeated-measures ANOVA
comparing PlanAndSolveCoT vs other methods.

This script reads from backtest_llm_factor/out_stock/Trades and aggregates
independent period returns for each run.

Outputs:
- analysis_ttest_plan_compare/paired_50runs_31tvs_mean_*.csv (for each method comparison)
- analysis_ttest_plan_compare/anova_50runs_results.csv
- analysis_ttest_plan_compare/pairwise_50runs_bonferroni.csv

Usage:
    python analysis_ttest_plan_compare/anova_50runs.py
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.anova import AnovaRM
from statsmodels.stats.multitest import multipletests


class MethodAggregator50Runs:
    """Aggregate returns across 50 runs and 31 TVs for statistical comparison."""

    def __init__(
        self,
        base_path: str = 'LLM-Predict-Stock-main/backtest_llm_factor/out_stock/Trades',
        companies: Optional[List[str]] = None,
        exp_count: int = 50,
        tv_count: int = 31,
        output_dir: str = 'analysis_ttest_plan_compare',
        temperature: str = 'temp1',
        verbose: bool = False,
    ):
        """Initialize aggregator."""
        self.base_path = Path(base_path)
        self.companies = companies or [
            '2308',
            '2317',
            '2330',
            '2382',
            '2412',
            '2454',
            '2881',
            '2882',
            '2891',
            '3711',
        ]
        self.exp_count = exp_count
        self.tv_count = tv_count
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.temperature = temperature
        self.verbose = verbose

    def _parse_date(self, date_val) -> str:
        """Helper to parse period_start/end."""
        d_str = str(date_val).strip()
        if len(d_str) == 8 and d_str.isdigit():
            return f"{d_str[:4]}-{d_str[4:6]}-{d_str[6:]}"
        return d_str

    def get_method_path(self, method_folder: str) -> Path:
        """Resolve method folder with temperature subdirectory."""
        base = self.base_path / method_folder / self.temperature
        candidates = [base / 'direct_llm', base]
        for c in candidates:
            if c.exists() and (c / 'exp1' / '1' / 'tv1').exists():
                return c
        if (base / 'direct_llm').exists():
            return base / 'direct_llm'
        return base

    def get_date_boundaries(
        self, method_path: Path, exp_idx: int, comp: str, tv_idx: int
    ) -> Tuple[str | None, str | None]:
        """Extract calendar boundaries for a specific TV."""
        summary_path = method_path / f'exp{exp_idx}' / '1' / f'tv{tv_idx}' / f'{comp}_tv{tv_idx}_test_summary.csv'

        if not summary_path.exists():
            return None, None

        try:
            df = pd.read_csv(summary_path)
            if df.empty or 'period_start' not in df.columns:
                return None, None

            start_date = self._parse_date(df['period_start'].iloc[0])

            # Try next TV for end date
            summary_next = method_path / f'exp{exp_idx}' / '1' / f'tv{tv_idx + 1}' / f'{comp}_tv{tv_idx + 1}_test_summary.csv'
            if summary_next.exists():
                df_next = pd.read_csv(summary_next)
                if not df_next.empty and 'period_start' in df_next.columns:
                    end_date = self._parse_date(df_next['period_start'].iloc[0])
                else:
                    end_date = self._parse_date(df['period_end'].iloc[0])
            else:
                end_date = self._parse_date(df['period_end'].iloc[0])

            return start_date, end_date
        except Exception:
            return None, None

    def calculate_period_return(
        self, trade_csv_path: Path, start_date: str, end_date: str, is_last_tv: bool
    ) -> float:
        """Calculate annualized return for a period."""
        try:
            if not trade_csv_path.exists():
                return np.nan

            df = pd.read_csv(trade_csv_path)
            if df.empty:
                return 0.0

            df['Date'] = pd.to_datetime(df['Date'])
            start_dt = pd.to_datetime(start_date)
            end_dt = pd.to_datetime(end_date)

            if is_last_tv:
                mask = (df['Date'] >= start_dt) & (df['Date'] <= end_dt)
            else:
                mask = (df['Date'] >= start_dt) & (df['Date'] < end_dt)

            period_df = df.loc[mask].copy()

            if period_df.empty:
                return 0.0

            period_df['gross_rtn'] = 1 + (period_df['net_profit_pct'] / 100)
            cumulative_return = period_df['gross_rtn'].prod() - 1

            days = (end_dt - start_dt).days
            if days <= 0:
                return np.nan

            ann_return = ((1 + cumulative_return) ** (365.0 / days)) - 1
            return ann_return * 100

        except Exception as e:
            if self.verbose:
                print(f'[Error] Failed for {trade_csv_path}: {e}')
            return np.nan

    def collect_returns(self, method_folder: str, use_median: bool = False) -> np.ndarray:
        """Collect annualized returns for all 50 runs."""
        method_path = self.get_method_path(method_folder)
        if self.verbose:
            print(f'[Info] Reading from: {method_path}')

        if not method_path.exists():
            raise FileNotFoundError(f'Method path not found: {method_path}')

        returns = []

        # Loop: 50 runs × 31 TVs (will skip if any don't exist)
        for exp_idx in range(1, self.exp_count + 1):
            run_values = []
            for tv_idx in range(1, self.tv_count + 1):
                tv_values = []

                # 10 companies
                for comp in self.companies:
                    start_date, end_date = self.get_date_boundaries(
                        method_path, exp_idx, comp, tv_idx
                    )

                    if not start_date or not end_date:
                        tv_values.append(np.nan)
                        continue

                    trade_csv = (
                        method_path
                        / f'exp{exp_idx}'
                        / '1'
                        / f'tv{tv_idx}'
                        / f'{comp}_tv{tv_idx}_test_trades.csv'
                    )
                    is_last = tv_idx == self.tv_count
                    val = self.calculate_period_return(trade_csv, start_date, end_date, is_last)
                    tv_values.append(val)

                # Aggregate companies for this TV
                arr = np.array(tv_values, dtype=float)
                if np.all(np.isnan(arr)):
                    run_values.append(np.nan)
                elif use_median:
                    run_values.append(np.nanmedian(arr))
                else:
                    run_values.append(np.nanmean(arr))

            returns.append(run_values)

        # Return as (50 runs,) array (mean across TVs for each run)
        arr = np.array(returns, dtype=float)
        if use_median:
            return np.nanmedian(arr, axis=1)
        return np.nanmean(arr, axis=1)

    def paired_ttest(self, x1: np.ndarray, x2: np.ndarray) -> Dict:
        """Perform paired t-test."""
        mask = ~np.isnan(x1) & ~np.isnan(x2)
        paired1 = x1[mask]
        paired2 = x2[mask]
        n = len(paired1)

        if n == 0:
            return {
                't_stat': np.nan,
                'p_value': np.nan,
                'n': 0,
                'mean_x1': np.nan,
                'mean_x2': np.nan,
                'mean_diff': np.nan,
                'std_diff': np.nan,
                'se_diff': np.nan,
            }

        dif = paired1 - paired2
        mean_diff = np.mean(dif)
        std_diff = np.std(dif, ddof=1)
        se_diff = std_diff / np.sqrt(n) if n > 0 else np.nan

        t_stat = mean_diff / se_diff if se_diff and se_diff != 0 else np.nan

        p_value = np.nan
        try:
            p_value = float(stats.t.sf(abs(t_stat), df=n - 1) * 2)
        except Exception:
            pass

        return {
            't_stat': t_stat,
            'p_value': p_value,
            'n': n,
            'mean_x1': float(np.mean(paired1)),
            'mean_x2': float(np.mean(paired2)),
            'mean_diff': float(mean_diff),
            'std_diff': float(std_diff),
            'se_diff': float(se_diff),
        }

    def compare_methods(
        self, method_mapping: Dict[str, str], reference_method: str = 'PlanAndSolveCoT'
    ) -> pd.DataFrame:
        """Compare reference method vs others."""
        print(f'Collecting returns for {reference_method}...')
        ref_returns = self.collect_returns(method_mapping[reference_method])
        print(f'  Shape: {ref_returns.shape}, NaN count: {np.isnan(ref_returns).sum()}')

        rows = []
        for name, folder in method_mapping.items():
            if name == reference_method:
                continue

            print(f'Collecting returns for {name}...')
            other_returns = self.collect_returns(folder)
            print(f'  Shape: {other_returns.shape}, NaN count: {np.isnan(other_returns).sum()}')

            result = self.paired_ttest(ref_returns, other_returns)

            rows.append(
                {
                    'compare_to': reference_method,
                    'vs_method': name,
                    'n': result['n'],
                    't_stat': result['t_stat'],
                    'p_value': result['p_value'],
                    'mean_ref': result['mean_x1'],
                    'mean_other': result['mean_x2'],
                    'mean_diff': result['mean_diff'],
                    'std_diff': result['std_diff'],
                    'se_diff': result['se_diff'],
                    'aggregation': 'mean',
                }
            )

        return pd.DataFrame(rows)


def run_anova_50runs(
    summary_df: pd.DataFrame, methods: List[str], output_dir: Path
) -> None:
    """Run repeated-measures ANOVA and post-hoc tests for 50 runs."""

    print('\n=== Repeated-Measures ANOVA (50 runs) ===')

    # Reshape to long format
    long = summary_df.melt(id_vars=['run'], var_name='method', value_name='return')

    # Run ANOVA
    aov = AnovaRM(long, 'return', 'run', within=['method']).fit()
    print(aov.summary())

    # Save ANOVA results
    anova_table = aov.summary().tables[0]
    anova_path = output_dir / 'anova_50runs_results.csv'
    anova_table.to_csv(anova_path, index=False)
    print(f'ANOVA results saved to: {anova_path}')

    print('\n=== Pairwise paired t-tests (Bonferroni-adjusted) ===')

    # Pairwise tests
    rows = []
    pvals = []
    comparisons = []
    tstats = []

    for i in range(len(methods)):
        for j in range(i + 1, len(methods)):
            m1 = methods[i]
            m2 = methods[j]
            x1 = summary_df[m1].to_numpy(dtype=float)
            x2 = summary_df[m2].to_numpy(dtype=float)
            mask = ~np.isnan(x1) & ~np.isnan(x2)
            t_stat, p_value = stats.ttest_rel(x1[mask], x2[mask])
            comparisons.append((m1, m2))
            pvals.append(p_value)
            tstats.append(t_stat)

    reject, p_adj, _, _ = multipletests(pvals, method='bonferroni')

    for (m1, m2), t_stat, p_value, padj, rej in zip(
        comparisons, tstats, pvals, p_adj, reject
    ):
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
        print(f'{m1} vs {m2}: t={t_stat:.4f}, p={p_value:.4g}, p_adj={padj:.4g}, sig={rej}')

    pairwise_df = pd.DataFrame(rows)
    pairwise_path = output_dir / 'pairwise_50runs_bonferroni.csv'
    pairwise_df.to_csv(pairwise_path, index=False)
    print(f'Pairwise results saved to: {pairwise_path}')


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Run ANOVA for 50 runs comparing PlanAndSolveCoT vs other methods.'
    )
    parser.add_argument(
        '--data-dir',
        default='LLM-Predict-Stock-main/backtest_llm_factor/out_stock/Trades',
        help='Base path to Trades folder',
    )
    parser.add_argument(
        '--output-dir',
        default='analysis_ttest_plan_compare',
        help='Output directory for results',
    )
    parser.add_argument(
        '--temperature',
        default='temp1',
        help='Temperature parameter folder name',
    )
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Enable verbose output',
    )

    args = parser.parse_args()

    agg = MethodAggregator50Runs(
        base_path=args.data_dir,
        output_dir=args.output_dir,
        temperature=args.temperature,
        verbose=args.verbose,
    )

    method_mapping = {
        'PlanAndSolveCoT': 'plan_and_solve_cot',
        'PlanSolveVerifyCoT': 'plan_solve_verify_cot',
        'FewShotCoT': 'few_shot_cot',
        'ZeroShotCoT': 'zero_shot_cot',
        'ContrastiveCoT': 'contrastive_cot',
        'SelfConsistencyCoT': 'self_consistency_cot',
    }

    print('=== Generating summary for 50 runs ===')
    summary_df = agg.compare_methods(method_mapping)
    print(summary_df)

    # Reconstruct a dataframe with per-run returns for ANOVA
    print('\n=== Building per-run returns for ANOVA ===')
    data_for_anova = {'run': list(range(1, 51))}

    for name, folder in method_mapping.items():
        print(f'Collecting returns for {name}...')
        returns = agg.collect_returns(folder)
        data_for_anova[name] = returns

    anova_df = pd.DataFrame(data_for_anova)
    print('\nPer-run returns (first 5 rows):')
    print(anova_df.head())
    print('\nGroup means:')
    print(anova_df.drop(columns=['run']).mean())

    run_anova_50runs(anova_df, list(method_mapping.keys()), Path(args.output_dir))


if __name__ == '__main__':
    main()
