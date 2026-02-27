"""Hyperparameter optimization engine."""

from typing import Dict, Any, Tuple, List
import numpy as np
from sklearn.model_selection import GridSearchCV, StratifiedKFold, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


class HPOEngine:
    """Hyperparameter optimization via cross-validated grid search.
    
    Performs systematic hyperparameter tuning for each recommended
    architecture using GridSearchCV with k-fold cross-validation.
    """
    
    def __init__(
        self,
        task_type: str = "classification",
        cv_folds: int = 5,
        random_state: int = 42,
        n_jobs: int = -1,
    ) -> None:
        """Initialize HPO engine.
        
        Args:
            task_type: "classification" or "regression".
            cv_folds: Number of cross-validation folds.
            random_state: Random seed.
            n_jobs: Number of jobs for parallel execution (-1 = all CPUs).
        """
        self.task_type = task_type
        self.cv_folds = cv_folds
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.results: List[Dict[str, Any]] = []
    
    def optimize(
        self,
        X: np.ndarray,
        y: np.ndarray,
        architectures: List[Tuple],
        normalize: bool = True,
    ) -> List[Dict[str, Any]]:
        """Perform HPO for all architectures.
        
        Args:
            X: Feature matrix (n_samples, n_features).
            y: Target vector (n_samples,).
            architectures: List of (model_class, param_grid, name) tuples.
            normalize: Whether to normalize features.
            
        Returns:
            List of result dicts, one per architecture.
        """
        # Normalize features if requested
        if normalize:
            scaler = StandardScaler()
            X = scaler.fit_transform(X)
        
        results = []
        
        for model_cls, param_grid, name in architectures:
            print(f"\n[HPO] Optimizing {name}...")
            
            # Create CV splitter
            if self.task_type == "classification":
                cv = StratifiedKFold(
                    n_splits=self.cv_folds,
                    shuffle=True,
                    random_state=self.random_state,
                )
            else:
                cv = KFold(
                    n_splits=self.cv_folds,
                    shuffle=True,
                    random_state=self.random_state,
                )
            
            # Build GridSearchCV
            if self.task_type == "classification":
                scoring = "f1_weighted"
            else:
                scoring = "r2"
            
            # Create estimator (some models don't support random_state)
            try:
                estimator = model_cls(random_state=self.random_state)
            except TypeError:
                # Model doesn't support random_state (e.g., LinearRegression)
                estimator = model_cls()
            
            grid_search = GridSearchCV(
                estimator=estimator,
                param_grid=param_grid,
                cv=cv,
                scoring=scoring,
                n_jobs=self.n_jobs,
                verbose=0,
            )
            
            # Fit
            try:
                grid_search.fit(X, y)
                
                result = {
                    "name": name,
                    "model_class": model_cls,
                    "best_model": grid_search.best_estimator_,
                    "best_params": grid_search.best_params_,
                    "best_score": float(grid_search.best_score_),
                    "cv_results": grid_search.cv_results_,
                    "n_trials": len(grid_search.cv_results_["params"]),
                    "status": "success",
                }
                
                print(f"[HPO] {name}: Best score = {result['best_score']:.4f}")
                print(f"      Best params: {result['best_params']}")
                
            except Exception as e:
                result = {
                    "name": name,
                    "model_class": model_cls,
                    "status": "failed",
                    "error": str(e),
                }
                print(f"[HPO] {name}: Failed with error: {e}")
            
            results.append(result)
        
        self.results = results
        return results
    
    def get_results(self) -> List[Dict[str, Any]]:
        """Get optimization results.
        
        Returns:
            List of result dicts.
        """
        return self.results
    
    def get_best_model(self) -> Tuple:
        """Get the best model overall.
        
        Returns:
            (best_model, best_score, name) tuple.
            
        Raises:
            ValueError: If no successful results found.
        """
        successful = [r for r in self.results if r.get("status") == "success"]
        
        if not successful:
            raise ValueError("No successful HPO results found")
        
        best = max(successful, key=lambda x: x.get("best_score", -np.inf))
        
        return (
            best["best_model"],
            best["best_score"],
            best["name"],
        )
    
    def summary(self) -> str:
        """Get summary of HPO results.
        
        Returns:
            Formatted string with results table.
        """
        lines = [
            "=" * 80,
            "HYPERPARAMETER OPTIMIZATION RESULTS",
            "=" * 80,
            f"{'Architecture':<40} {'Score':<15} {'Trials':<10} {'Status'}",
            "-" * 80,
        ]
        
        for result in self.results:
            name = result.get("name", "Unknown")[:35]
            status = result.get("status", "unknown")
            
            if status == "success":
                score = result.get("best_score", 0.0)
                trials = result.get("n_trials", 0)
                lines.append(f"{name:<40} {score:<15.4f} {trials:<10} {status}")
            else:
                lines.append(f"{name:<40} {'N/A':<15} {'N/A':<10} {status}")
        
        lines.append("=" * 80)
        
        return "\n".join(lines)
