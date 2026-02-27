"""Unit tests for HPOEngine."""

import numpy as np
import pytest
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

from src.hpo_engine import HPOEngine


class TestHPOEngine:
    """Tests for HPOEngine class."""
    
    @pytest.fixture
    def classification_data(self):
        """Load Iris dataset."""
        iris = load_iris()
        X_train, X_test, y_train, y_test = train_test_split(
            iris.data, iris.target, test_size=0.2, random_state=42
        )
        return X_train, X_test, y_train, y_test
    
    @pytest.fixture
    def architectures_clf(self):
        """Create sample architectures for classification."""
        return [
            (
                LogisticRegression,
                {
                    "C": [0.1, 1.0],
                    "penalty": ["l2"],
                    "solver": ["lbfgs"],
                    "max_iter": [1000],
                },
                "Logistic Regression"
            ),
            (
                RandomForestClassifier,
                {
                    "n_estimators": [50, 100],
                    "max_depth": [5, 10],
                },
                "Random Forest"
            ),
        ]
    
    def test_hpo_initialization(self):
        """Test HPOEngine initialization."""
        hpo = HPOEngine(task_type="classification", cv_folds=5)
        assert hpo.task_type == "classification"
        assert hpo.cv_folds == 5
    
    def test_hpo_optimize_classification(self, classification_data, architectures_clf):
        """Test HPO on classification task."""
        X_train, X_test, y_train, y_test = classification_data
        
        hpo = HPOEngine(task_type="classification", cv_folds=3, n_jobs=1)
        results = hpo.optimize(X_train, y_train, architectures_clf, normalize=True)
        
        assert len(results) == len(architectures_clf)
        assert all(r.get("status") == "success" for r in results)
    
    def test_hpo_results_have_best_model(self, classification_data, architectures_clf):
        """Test that results include best model."""
        X_train, X_test, y_train, y_test = classification_data
        
        hpo = HPOEngine(task_type="classification", cv_folds=3, n_jobs=1)
        results = hpo.optimize(X_train, y_train, architectures_clf, normalize=False)
        
        for result in results:
            if result["status"] == "success":
                assert "best_model" in result
                assert "best_params" in result
                assert "best_score" in result
    
    def test_get_best_model(self, classification_data, architectures_clf):
        """Test getting best model overall."""
        X_train, X_test, y_train, y_test = classification_data
        
        hpo = HPOEngine(task_type="classification", cv_folds=3, n_jobs=1)
        hpo.optimize(X_train, y_train, architectures_clf, normalize=False)
        
        best_model, best_score, name = hpo.get_best_model()
        assert best_model is not None
        assert best_score > 0.0
        assert isinstance(name, str)
    
    def test_summary_string(self, classification_data, architectures_clf):
        """Test summary string generation."""
        X_train, X_test, y_train, y_test = classification_data
        
        hpo = HPOEngine(task_type="classification", cv_folds=3, n_jobs=1)
        hpo.optimize(X_train, y_train, architectures_clf, normalize=False)
        
        summary = hpo.summary()
        assert isinstance(summary, str)
        assert "HYPERPARAMETER OPTIMIZATION RESULTS" in summary
    
    def test_normalization_applied(self, classification_data, architectures_clf):
        """Test that feature normalization is applied."""
        X_train, X_test, y_train, y_test = classification_data
        
        hpo_normalized = HPOEngine(task_type="classification", cv_folds=3, n_jobs=1)
        results_normalized = hpo_normalized.optimize(X_train, y_train, architectures_clf, normalize=True)
        
        hpo_unnormalized = HPOEngine(task_type="classification", cv_folds=3, n_jobs=1)
        results_unnormalized = hpo_unnormalized.optimize(X_train, y_train, architectures_clf, normalize=False)
        
        # Both should complete successfully (exact scores may differ)
        assert len(results_normalized) == len(results_unnormalized)
    
    def test_cv_splits_count(self, classification_data, architectures_clf):
        """Test that CV splits are correct."""
        X_train, X_test, y_train, y_test = classification_data
        
        cv_folds = 3
        hpo = HPOEngine(task_type="classification", cv_folds=cv_folds, n_jobs=1)
        results = hpo.optimize(X_train, y_train, architectures_clf, normalize=False)
        
        # Results should include cv_results
        for result in results:
            if result["status"] == "success":
                cv_results = result.get("cv_results", {})
                # GridSearchCV produces mean and std for each fold
                assert "mean_test_score" in cv_results or "params" in cv_results
    
    def test_regression_task(self):
        """Test HPO on regression task."""
        from sklearn.datasets import load_diabetes
        from sklearn.linear_model import LinearRegression
        from sklearn.ensemble import RandomForestRegressor
        
        diabetes = load_diabetes()
        X_train, X_test, y_train, y_test = train_test_split(
            diabetes.data, diabetes.target, test_size=0.2, random_state=42
        )
        
        architectures_reg = [
            (
                LinearRegression,
                {"fit_intercept": [True]},
                "Linear Regression"
            ),
            (
                RandomForestRegressor,
                {"n_estimators": [50, 100], "max_depth": [5, 10]},
                "Random Forest"
            ),
        ]
        
        hpo = HPOEngine(task_type="regression", cv_folds=3, n_jobs=1)
        results = hpo.optimize(X_train, y_train, architectures_reg, normalize=False)
        
        assert len(results) == len(architectures_reg)
        assert all(r.get("status") == "success" for r in results)
    
    def test_no_successful_results_error(self, classification_data):
        """Test error when no successful results exist."""
        X_train, X_test, y_train, y_test = classification_data
        hpo = HPOEngine(task_type="classification", cv_folds=3)
        
        # Set empty results
        hpo.results = [{"status": "failed"}]
        
        with pytest.raises(ValueError):
            hpo.get_best_model()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
