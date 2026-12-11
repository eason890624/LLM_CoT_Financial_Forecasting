import os
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple
import argparse


class MethodComparator:
    """Compare trading strategy methods using paired t-tests across multiple TVs."""
    
    def __init__(
        self,
        base_path: str = 'backtest_llm_factor/out_stock/Trades',
        companies: List[str] = None,
        exp_count: int = 50,
        tv_count: int = 30,
        output_dir: str = 'analysis_ttest_plan_compare',
        verbose: bool = False
    ):
        """
        Initialize the comparator.
        
        Args:
            base_path: Base path to Trades folder
            companies: List of company IDs (10-digit stock codes)
            exp_count: Number of experiments/runs (typically 30)
            tv_count: Number of Time Versions (TVs) to average across (typically 30)
            output_dir: Output directory for results
        """
        bp = Path(base_path)
        if not bp.is_absolute():
            repo_root = Path(__file__).resolve().parents[1]
            bp = repo_root / base_path
        self.base_path = bp
        self.companies = companies or ['2308','2317','2330','2382','2412','2454','2881','2882','2891','3711']
        self.exp_count = exp_count
        self.tv_count = tv_count
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        self.verbose = verbose
    
    def collect_mean_across_companies(
        self,
        method_folder: str,
        use_median: bool = False
    ) -> Tuple[np.ndarray, List[str]]:
        """
        Collect annualized returns for each experiment, aggregated across companies AND all TVs.
        
        Args:
            method_folder: Subfolder name under Trades (e.g., 'plan_and_solve_cot')
            use_median: If True, use median instead of mean for aggregation
            
        Returns:
            Tuple of (aggregated_values_array_per_run, missing_files_list)
        """
        method_root = self.base_path / method_folder
        method_path = None
        
        # 尋找基準路徑 (以 exp1/1/tv1 作為探測基準)
        candidates = [method_root / 'temp1' / 'direct_llm', method_root / 'temp1', method_root / 'direct_llm', method_root]
        for c in candidates:
            if c.exists():
                test_path = c / 'exp1' / '1' / 'tv1'
                if test_path.exists():
                    method_path = c
                    break
                    
        if method_path is None and method_root.exists():
            for p in method_root.rglob('*'):
                if (p / 'exp1' / '1' / 'tv1').exists():
                    method_path = p
                    break
                    
        if method_path is None:
            method_path = method_root
            
        if getattr(self, 'verbose', False):
            print(f"[diagnostic] method_root={method_root} -> method_path={method_path}")
            
        aggreg_runs = []
        missing = []
        
        # 遍歷 30 個 Runs
        for i in range(1, self.exp_count + 1):
            tv_aggreg = []
            
            # 遍歷 30 個 TVs
            for t in range(1, self.tv_count + 1):
                tv_str = f"tv{t}"
                comp_vals = []
                
                # 遍歷 10 間公司
                for comp in self.companies:
                    file_path = method_path / f'exp{i}' / '1' / tv_str / f"{comp}_{tv_str}_test_summary.csv"
                    
                    if not file_path.exists():
                        missing.append(str(file_path))
                        comp_vals.append(np.nan)
                        continue
                    
                    try:
                        df = pd.read_csv(file_path)
                        if 'annualized_return_pct' in df.columns:
                            v = df.loc[0, 'annualized_return_pct']
                        elif 'annualized_return' in df.columns:
                            v = df.loc[0, 'annualized_return']
                        else:
                            v = np.nan
                            for col in df.columns:
                                if 'annual' in col.lower():
                                    v = df.loc[0, col]
                                    break
                        v = float(v) if pd.notna(v) else np.nan
                        comp_vals.append(v)
                    except Exception as e:
                        missing.append(f"{file_path} parse error: {e}")
                        comp_vals.append(np.nan)
                
                # 第一層聚合：計算單一 TV 內所有公司的平均 (或中位數)
                arr_comp = np.array(comp_vals, dtype=float)
                if np.all(np.isnan(arr_comp)):
                    tv_aggreg.append(np.nan)
                elif use_median:
                    tv_aggreg.append(np.nanmedian(arr_comp))
                else:
                    tv_aggreg.append(np.nanmean(arr_comp))
            
            # 第二層聚合：計算單一 Run 內所有 TV 的平均 (或中位數)
            arr_tv = np.array(tv_aggreg, dtype=float)
            if np.all(np.isnan(arr_tv)):
                aggreg_runs.append(np.nan)
            elif use_median:
                aggreg_runs.append(np.nanmedian(arr_tv))
            else:
                aggreg_runs.append(np.nanmean(arr_tv))
        
        return np.array(aggreg_runs, dtype=float), missing
    
    def paired_ttest(self, x1: np.ndarray, x2: np.ndarray) -> Dict:
        """Perform paired t-test on two samples."""
        mask = ~np.isnan(x1) & ~np.isnan(x2)
        paired1 = x1[mask]
        paired2 = x2[mask]
        n = len(paired1)
        
        if n == 0:
            return {
                't_stat': np.nan, 'p_value': np.nan, 'n': 0,
                'mean_x1': np.nan, 'mean_x2': np.nan,
                'mean_diff': np.nan, 'std_diff': np.nan, 'se_diff': np.nan
            }
        
        dif = paired1 - paired2
        mean_diff = np.mean(dif)
        std_diff = np.std(dif, ddof=1)
        se_diff = std_diff / np.sqrt(n)
        t_stat = mean_diff / se_diff if se_diff != 0 else np.nan
        
        p_value = np.nan
        try:
            from scipy import stats
            p_value = float(stats.t.sf(abs(t_stat), df=n-1) * 2)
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
            'se_diff': float(se_diff)
        }
    
    def compare_methods(
        self,
        method_mapping: Dict[str, str],
        reference_method: str = 'PlanAndSolveCoT',
        use_median: bool = False
    ) -> pd.DataFrame:
        """Compare reference method against all other methods."""
        ref_folder = method_mapping[reference_method]
        ref_means, ref_miss = self.collect_mean_across_companies(ref_folder, use_median)
        
        summary_rows = []
        
        for name, folder in method_mapping.items():
            if name == reference_method:
                continue
            
            means, miss = self.collect_mean_across_companies(folder, use_median)
            result = self.paired_ttest(ref_means, means)
            
            summary_rows.append({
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
                'aggregation': 'median' if use_median else 'mean'
            })
            
            # Save per-run paired CSV
            filename = f"paired_{self.exp_count}runs_{self.tv_count}tvs_mean_{reference_method}_vs_{name}.csv"
            csv_data = {
                'exp': np.arange(1, self.exp_count + 1),
                f'{reference_method}': ref_means,
                f'{name}': means
            }
            pd.DataFrame(csv_data).to_csv(self.output_dir / filename, index=False)
        
        summary_df = pd.DataFrame(summary_rows)
        summary_filename = f"multi_method_summary_{self.exp_count}runs_{self.tv_count}tvs_{reference_method}.csv"
        summary_df.to_csv(self.output_dir / summary_filename, index=False)
        
        return summary_df
    
    def print_summary(self, summary_df: pd.DataFrame) -> None:
        """Pretty print comparison summary."""
        print("\n" + "="*105)
        print(f"Comparison: {len(summary_df)} Method(s) | Companies: {len(self.companies)}")
        print(f"Scope: {self.exp_count} Runs averaged across {self.tv_count} TVs per Run")
        print(f"Data saved to: {self.output_dir}")
        print("="*105)
        print(summary_df.to_string(index=False))
        print("="*105 + "\n")


def main():
    parser = argparse.ArgumentParser(description='Compare trading strategy methods using paired t-tests across multiple TVs')
    parser.add_argument('--base-path', default='backtest_llm_factor/out_stock/Trades',
                        help='Base path to Trades folder')
    parser.add_argument('--output-dir', default='analysis_ttest_plan_compare',
                        help='Output directory for results')
    parser.add_argument('--tv-count', type=int, default=30, 
                        help='Number of Time Versions to aggregate (e.g., 30 for tv1~tv30)')
    parser.add_argument('--median', action='store_true', help='Use median for aggregation instead of mean')
    parser.add_argument('--reference', default='PlanAndSolveCoT',
                        help='Reference method for comparison')
    parser.add_argument('--exp-count', type=int, default=50, help='Number of experiments/runs')
    
    args = parser.parse_args()
    
    methods = {
        'PlanAndSolveCoT': 'plan_and_solve_cot',
        'PlanSolveVerifyCoT': 'plan_solve_verify_cot',
        'FewShotCoT': 'few_shot_cot',
        'ZeroShotCoT': 'zero_shot_cot',
        'ContrastiveCoT': 'contrastive_cot',
        # 'SelfConsistencyCoT': 'self_consistency_cot',
    }
    
    comp = MethodComparator(
        base_path=args.base_path,
        exp_count=args.exp_count,
        tv_count=args.tv_count,
        output_dir=args.output_dir
    )
    
    summary = comp.compare_methods(methods, reference_method=args.reference, use_median=args.median)
    comp.print_summary(summary)


if __name__ == '__main__':
    main()