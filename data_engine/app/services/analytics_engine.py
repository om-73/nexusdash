import os
import time
import importlib.util
import pandas as pd
import numpy as np
from typing import Dict, Any, Optional, List

class AnalyticsEngine:
    """
    High-performance, out-of-core analytics engine supporting:
    - DuckDB for vectorized zero-copy in-process SQL execution
    - Polars for multithreaded lazy columnar evaluation
    - Fallback to SQLite / Pandas chunked processing for 100% free offline environments
    """
    def __init__(self):
        # Lightweight module spec check avoids heavy C++ dynamic library load on server boot
        self.has_duckdb = importlib.util.find_spec("duckdb") is not None
        self.has_polars = importlib.util.find_spec("polars") is not None

    def execute_sql(self, sql_query: str, df: Optional[pd.DataFrame] = None, file_path: Optional[str] = None) -> Dict[str, Any]:
        start_time = time.time()
        
        # 1. DuckDB Fast Path (Zero-copy vectorized SQL execution)
        if self.has_duckdb:
            try:
                import duckdb
                con = duckdb.connect(database=":memory:")
                if df is not None:
                    con.register("dataset", df)
                    con.register("df", df)
                elif file_path and os.path.exists(file_path):
                    con.execute(f"CREATE VIEW dataset AS SELECT * FROM '{file_path}'")
                    con.execute(f"CREATE VIEW df AS SELECT * FROM '{file_path}'")
                
                result_df = con.execute(sql_query).fetchdf()
                duration_ms = int((time.time() - start_time) * 1000)
                
                clean_df = result_df.replace([np.inf, -np.inf], None)
                records = clean_df.head(100).where(pd.notnull(clean_df), None).to_dict(orient="records")
                return {
                    "engine": "DuckDB Vectorized",
                    "total_rows": len(result_df),
                    "columns": list(result_df.columns),
                    "duration_ms": duration_ms,
                    "preview": records
                }
            except Exception as duck_err:
                print(f"[AnalyticsEngine DuckDB Notice] Falling back: {duck_err}")

        # 2. SQLite / Pandas Fallback (100% standard library)
        try:
            import sqlite3
            con = sqlite3.connect(":memory:")
            if df is not None:
                # Limit memory copy if df is large
                sample_df = df if len(df) <= 50000 else df.head(50000)
                sample_df.to_sql("dataset", con, index=False)
                sample_df.to_sql("df", con, index=False)
            
            result_df = pd.read_sql_query(sql_query, con)
            duration_ms = int((time.time() - start_time) * 1000)
            clean_df = result_df.replace([np.inf, -np.inf], None)
            records = clean_df.head(100).where(pd.notnull(clean_df), None).to_dict(orient="records")
            return {
                "engine": "SQLite Analytical",
                "total_rows": len(result_df),
                "columns": list(result_df.columns),
                "duration_ms": duration_ms,
                "preview": records
            }
        except Exception as sql_err:
            raise ValueError(f"SQL Execution Error: {str(sql_err)}")

    def compute_psi(self, baseline_series: pd.Series, target_series: pd.Series, num_bins: int = 10) -> float:
        """
        Calculates Population Stability Index (PSI) between baseline distribution and new distribution.
        PSI < 0.1: No significant drift
        0.1 <= PSI < 0.25: Moderate drift
        PSI >= 0.25: Significant drift
        """
        try:
            b_clean = pd.to_numeric(baseline_series, errors='coerce').dropna()
            t_clean = pd.to_numeric(target_series, errors='coerce').dropna()
            if len(b_clean) < 10 or len(t_clean) < 10:
                return 0.0

            # Generate quantiles from baseline
            quantiles = np.linspace(0, 1, num_bins + 1)
            bins = np.percentile(b_clean, quantiles * 100)
            bins = np.unique(bins)
            if len(bins) < 2:
                return 0.0
            bins[0] = -np.inf
            bins[-1] = np.inf

            b_counts = pd.cut(b_clean, bins=bins).value_counts(sort=False)
            t_counts = pd.cut(t_clean, bins=bins).value_counts(sort=False)

            b_pct = (b_counts / len(b_clean)).values + 1e-4
            t_pct = (t_counts / len(t_clean)).values + 1e-4

            psi_val = np.sum((t_pct - b_pct) * np.log(t_pct / b_pct))
            return round(float(max(0.0, psi_val)), 4)
        except Exception:
            return 0.0

    def detect_dataset_drift(self, baseline_df: pd.DataFrame, current_df: pd.DataFrame) -> Dict[str, Any]:
        """
        Comprehensive data drift detection calculating PSI and Kolmogorov-Smirnov test.
        """
        from scipy import stats
        drift_results = []
        significant_drift_count = 0
        moderate_drift_count = 0

        common_numeric_cols = [
            c for c in baseline_df.select_dtypes(include=np.number).columns 
            if c in current_df.columns and pd.api.types.is_numeric_dtype(current_df[c])
        ]

        for col in common_numeric_cols[:25]:
            b_col = baseline_df[col].dropna()
            c_col = current_df[col].dropna()
            if len(b_col) < 5 or len(c_col) < 5:
                continue

            psi = self.compute_psi(b_col, c_col)
            
            # Kolmogorov-Smirnov 2-sample test
            try:
                ks_res = stats.ks_2samp(b_col, c_col)
                ks_stat = round(float(ks_res.statistic), 4)
                p_val = round(float(ks_res.pvalue), 4)
            except Exception:
                ks_stat = 0.0
                p_val = 1.0

            if psi >= 0.25 or (ks_stat > 0.3 and p_val < 0.01):
                status = "significant"
                significant_drift_count += 1
            elif psi >= 0.10 or (ks_stat > 0.15 and p_val < 0.05):
                status = "moderate"
                moderate_drift_count += 1
            else:
                status = "none"

            drift_results.append({
                "feature": col,
                "psi": psi,
                "ks_statistic": ks_stat,
                "p_value": p_val,
                "status": status,
                "baseline_mean": round(float(b_col.mean()), 3),
                "current_mean": round(float(c_col.mean()), 3)
            })

        overall_status = "none"
        if significant_drift_count > 0:
            overall_status = "significant"
        elif moderate_drift_count > 0:
            overall_status = "moderate"

        return {
            "overall_status": overall_status,
            "features_evaluated": len(drift_results),
            "significant_drifts": significant_drift_count,
            "moderate_drifts": moderate_drift_count,
            "feature_metrics": drift_results
        }

analytics_engine = AnalyticsEngine()
