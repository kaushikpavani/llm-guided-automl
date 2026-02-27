"""Data profiler for analyzing dataset characteristics."""

from typing import Dict, Any, Union
import numpy as np
import pandas as pd
from scipy import stats


class DataProfiler:
    """Analyzes dataset properties for AutoML reasoning.
    
    Computes statistical summaries, feature characteristics, and target
    distribution to support agentic architecture recommendation.
    """
    
    def __init__(self, random_state: int = 42) -> None:
        """Initialize profiler.
        
        Args:
            random_state: Random seed for reproducibility.
        """
        self.random_state = random_state
        self.profile: Dict[str, Any] = {}
    
    def profile_dataset(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
        feature_names: list = None,
    ) -> Dict[str, Any]:
        """Profile a dataset.
        
        Args:
            X: Feature matrix (n_samples, n_features).
            y: Target vector (n_samples,).
            feature_names: Optional feature names. Auto-generated if None.
            
        Returns:
            Dictionary with comprehensive dataset profile.
            
        Raises:
            ValueError: If X and y have mismatched sample counts.
        """
        # Convert to numpy/pandas for consistent handling
        X = np.asarray(X) if not isinstance(X, (pd.DataFrame, np.ndarray)) else X
        y = np.asarray(y) if not isinstance(y, (pd.Series, np.ndarray)) else y
        
        if isinstance(X, pd.DataFrame):
            X_arr = X.values
            if feature_names is None:
                feature_names = X.columns.tolist()
        else:
            X_arr = X
        
        if isinstance(y, pd.Series):
            y_arr = y.values
        else:
            y_arr = y
        
        if X_arr.shape[0] != y_arr.shape[0]:
            raise ValueError(f"X and y must have same n_samples: {X_arr.shape[0]} != {y_arr.shape[0]}")
        
        n_samples, n_features = X_arr.shape
        
        if feature_names is None:
            feature_names = [f"feature_{i}" for i in range(n_features)]
        
        # Determine task type
        unique_classes = len(np.unique(y_arr))
        if unique_classes <= 2 or (unique_classes <= 20 and np.all(np.isin(y_arr, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]))):
            task_type = "classification"
        else:
            task_type = "regression"
        
        # Feature type analysis
        numeric_count = 0
        categorical_count = 0
        for col in X_arr.T:
            try:
                float(col[0])
                numeric_count += 1
            except (ValueError, TypeError):
                categorical_count += 1
        
        # Correlation analysis (numeric features only)
        numeric_cols = []
        for i, col in enumerate(X_arr.T):
            try:
                float(col[0])
                numeric_cols.append(col)
            except (ValueError, TypeError):
                pass
        
        avg_correlation = self._compute_avg_correlation(numeric_cols) if numeric_cols else 0.0
        
        # Class distribution (if classification)
        class_distribution = {}
        imbalance_ratio = 1.0
        if task_type == "classification":
            unique, counts = np.unique(y_arr, return_counts=True)
            class_distribution = {str(int(u)): int(c) for u, c in zip(unique, counts)}
            # Compute imbalance as max_class_freq / min_class_freq
            if len(counts) > 0:
                imbalance_ratio = float(np.max(counts) / (np.min(counts) + 1e-10))
        
        # Feature statistics
        feature_stats = self._compute_feature_stats(X_arr, feature_names)
        
        # Dimensionality assessment
        dimensionality_ratio = n_features / max(n_samples, 1)
        
        self.profile = {
            "n_samples": int(n_samples),
            "n_features": int(n_features),
            "feature_names": feature_names,
            "feature_types": {
                "numeric": numeric_count,
                "categorical": categorical_count,
            },
            "task_type": task_type,
            "unique_classes": int(unique_classes) if task_type == "classification" else None,
            "class_distribution": class_distribution,
            "imbalance_ratio": float(imbalance_ratio),
            "avg_feature_correlation": float(avg_correlation),
            "dimensionality_ratio": float(dimensionality_ratio),
            "feature_stats": feature_stats,
            "sparsity": self._estimate_sparsity(X_arr),
        }
        
        return self.profile
    
    def _compute_avg_correlation(self, numeric_cols: list) -> float:
        """Compute average absolute pairwise correlation.
        
        Args:
            numeric_cols: List of numeric feature columns.
            
        Returns:
            Average absolute correlation value [0, 1].
        """
        if len(numeric_cols) < 2:
            return 0.0
        
        # Stack into matrix
        X_numeric = np.column_stack(numeric_cols)
        
        # Correlation matrix
        corr_matrix = np.corrcoef(X_numeric.T)
        
        # Average of upper triangle (excluding diagonal)
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
        correlations = corr_matrix[mask]
        
        if len(correlations) == 0:
            return 0.0
        
        return float(np.mean(np.abs(correlations)))
    
    def _compute_feature_stats(self, X: np.ndarray, feature_names: list) -> Dict[str, Dict[str, float]]:
        """Compute statistics for each feature.
        
        Args:
            X: Feature matrix.
            feature_names: Feature names.
            
        Returns:
            Dictionary with mean, std, min, max for each feature.
        """
        stats_dict = {}
        
        for i, name in enumerate(feature_names[:10]):  # Limit to first 10 for brevity
            col = X[:, i]
            try:
                col_float = col.astype(float)
                stats_dict[name] = {
                    "mean": float(np.mean(col_float)),
                    "std": float(np.std(col_float)),
                    "min": float(np.min(col_float)),
                    "max": float(np.max(col_float)),
                }
            except (ValueError, TypeError):
                stats_dict[name] = {"type": "categorical"}
        
        return stats_dict
    
    def _estimate_sparsity(self, X: np.ndarray) -> float:
        """Estimate sparsity (fraction of zero values).
        
        Args:
            X: Feature matrix.
            
        Returns:
            Sparsity fraction [0, 1].
        """
        zero_fraction = np.sum(X == 0) / X.size
        return float(zero_fraction)
    
    def get_profile(self) -> Dict[str, Any]:
        """Get current profile.
        
        Returns:
            Stored profile dictionary.
        """
        return self.profile
    
    def summary_string(self) -> str:
        """Generate human-readable profile summary.
        
        Returns:
            Formatted string describing dataset.
        """
        p = self.profile
        
        lines = [
            "=" * 60,
            "DATASET PROFILE SUMMARY",
            "=" * 60,
            f"Samples: {p.get('n_samples', 'N/A')}",
            f"Features: {p.get('n_features', 'N/A')}",
            f"Task Type: {p.get('task_type', 'N/A')}",
            f"Feature Types: {p.get('feature_types', {})}",
            f"Class Distribution: {p.get('class_distribution', 'N/A')}",
            f"Imbalance Ratio: {p.get('imbalance_ratio', 1.0):.2f}",
            f"Avg Feature Correlation: {p.get('avg_feature_correlation', 0.0):.3f}",
            f"Dimensionality Ratio: {p.get('dimensionality_ratio', 0.0):.3f}",
            f"Sparsity: {p.get('sparsity', 0.0):.3f}",
            "=" * 60,
        ]
        
        return "\n".join(lines)
