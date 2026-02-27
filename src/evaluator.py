"""Model evaluation and comparison."""

from typing import Dict, Any, List
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    mean_squared_error,
    mean_absolute_error,
    r2_score,
)


class Evaluator:
    """Evaluates and compares model performance.
    
    Computes standard ML metrics and generates comparison reports
    between LLM-guided architecture selection and baseline models.
    """
    
    def __init__(self, task_type: str = "classification") -> None:
        """Initialize evaluator.
        
        Args:
            task_type: "classification" or "regression".
        """
        self.task_type = task_type
        self.results: List[Dict[str, Any]] = []
    
    def evaluate(
        self,
        model,
        X_test: np.ndarray,
        y_test: np.ndarray,
        model_name: str = "Unknown",
    ) -> Dict[str, Any]:
        """Evaluate a model on test data.
        
        Args:
            model: Fitted scikit-learn model.
            X_test: Test features.
            y_test: Test labels/values.
            model_name: Name of the model.
            
        Returns:
            Dictionary with metrics.
        """
        y_pred = model.predict(X_test)
        
        result = {
            "model_name": model_name,
            "status": "success",
        }
        
        if self.task_type == "classification":
            result.update(self._evaluate_classification(y_test, y_pred))
        else:
            result.update(self._evaluate_regression(y_test, y_pred))
        
        return result
    
    def _evaluate_classification(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """Compute classification metrics.
        
        Args:
            y_true: True labels.
            y_pred: Predicted labels.
            
        Returns:
            Dictionary with classification metrics.
        """
        metrics = {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
            "f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        }
        
        # Try to compute ROC-AUC for binary classification
        try:
            if len(np.unique(y_true)) == 2:
                metrics["roc_auc"] = float(roc_auc_score(y_true, y_pred))
        except Exception:
            pass
        
        return metrics
    
    def _evaluate_regression(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """Compute regression metrics.
        
        Args:
            y_true: True values.
            y_pred: Predicted values.
            
        Returns:
            Dictionary with regression metrics.
        """
        mse = mean_squared_error(y_true, y_pred)
        
        metrics = {
            "mse": float(mse),
            "rmse": float(np.sqrt(mse)),
            "mae": float(mean_absolute_error(y_true, y_pred)),
            "r2": float(r2_score(y_true, y_pred)),
        }
        
        return metrics
    
    def compare_models(self, test_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Compare multiple models.
        
        Args:
            test_results: List of evaluation results (from evaluate()).
            
        Returns:
            Comparison summary dict.
        """
        comparison = {
            "num_models": len(test_results),
            "results": test_results,
        }
        
        if self.task_type == "classification":
            key_metric = "f1"
        else:
            key_metric = "r2"
        
        valid_results = [r for r in test_results if key_metric in r]
        
        if valid_results:
            best = max(valid_results, key=lambda x: x.get(key_metric, -np.inf))
            comparison["best_model"] = best["model_name"]
            comparison["best_score"] = best.get(key_metric, 0.0)
        
        return comparison
    
    def summary_table(self, test_results: List[Dict[str, Any]]) -> str:
        """Generate summary table of results.
        
        Args:
            test_results: List of evaluation results.
            
        Returns:
            Formatted table string.
        """
        lines = [
            "=" * 100,
            "MODEL EVALUATION RESULTS",
            "=" * 100,
        ]
        
        if not test_results:
            return "\n".join(lines + ["No results to display"])
        
        # Determine which metrics to show
        first_result = test_results[0]
        metric_keys = [k for k in first_result.keys() if isinstance(first_result[k], (int, float))]
        
        # Header
        header = f"{'Model':<40}"
        for key in metric_keys:
            header += f" {key:<12}"
        lines.append(header)
        lines.append("-" * 100)
        
        # Rows
        for result in test_results:
            row = f"{result.get('model_name', 'Unknown'):<40}"
            for key in metric_keys:
                val = result.get(key, None)
                if val is not None:
                    row += f" {val:<12.4f}"
                else:
                    row += f" {'N/A':<12}"
            lines.append(row)
        
        lines.append("=" * 100)
        
        return "\n".join(lines)
