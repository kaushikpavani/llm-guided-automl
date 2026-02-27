"""Unit tests for DataProfiler."""

import numpy as np
import pytest
from sklearn.datasets import load_iris, load_wine

from src.data_profiler import DataProfiler


class TestDataProfiler:
    """Tests for DataProfiler class."""
    
    @pytest.fixture
    def iris_data(self):
        """Load iris dataset."""
        iris = load_iris()
        return iris.data, iris.target
    
    @pytest.fixture
    def wine_data(self):
        """Load wine dataset."""
        wine = load_wine()
        return wine.data, wine.target
    
    def test_profile_dataset_iris(self, iris_data):
        """Test profiling Iris dataset."""
        X, y = iris_data
        profiler = DataProfiler()
        profile = profiler.profile_dataset(X, y)
        
        assert profile["n_samples"] == 150
        assert profile["n_features"] == 4
        assert profile["task_type"] == "classification"
        assert profile["unique_classes"] == 3
        assert "class_distribution" in profile
        assert len(profile["class_distribution"]) == 3
    
    def test_profile_dataset_wine(self, wine_data):
        """Test profiling Wine dataset."""
        X, y = wine_data
        profiler = DataProfiler()
        profile = profiler.profile_dataset(X, y)
        
        assert profile["n_samples"] == 178
        assert profile["n_features"] == 13
        assert profile["task_type"] == "classification"
        assert profile["unique_classes"] == 3
    
    def test_profile_shape_mismatch(self):
        """Test that mismatched X, y shapes raise error."""
        X = np.random.randn(100, 5)
        y = np.random.randn(50)
        profiler = DataProfiler()
        
        with pytest.raises(ValueError):
            profiler.profile_dataset(X, y)
    
    def test_feature_names_auto_generated(self):
        """Test that feature names are auto-generated if not provided."""
        X = np.random.randn(50, 3)
        y = np.random.randint(0, 2, 50)
        profiler = DataProfiler()
        profile = profiler.profile_dataset(X, y)
        
        assert len(profile["feature_names"]) == 3
        assert all(name.startswith("feature_") for name in profile["feature_names"])
    
    def test_feature_names_provided(self):
        """Test that provided feature names are respected."""
        X = np.random.randn(50, 3)
        y = np.random.randint(0, 2, 50)
        names = ["age", "income", "score"]
        profiler = DataProfiler()
        profile = profiler.profile_dataset(X, y, feature_names=names)
        
        assert profile["feature_names"] == names
    
    def test_imbalance_ratio(self):
        """Test imbalance ratio computation."""
        X = np.random.randn(100, 5)
        y = np.array([0] * 90 + [1] * 10)  # 9:1 imbalance
        profiler = DataProfiler()
        profile = profiler.profile_dataset(X, y)
        
        # Ratio should be 90/10 = 9.0
        assert abs(profile["imbalance_ratio"] - 9.0) < 0.1
    
    def test_feature_correlation(self):
        """Test feature correlation computation."""
        # Create correlated features
        X = np.column_stack([
            np.arange(100),
            np.arange(100) + np.random.randn(100),
            np.random.randn(100),
        ])
        y = np.random.randint(0, 2, 100)
        profiler = DataProfiler()
        profile = profiler.profile_dataset(X, y)
        
        # Should have some correlation
        assert profile["avg_feature_correlation"] > 0.0
    
    def test_sparsity_estimation(self):
        """Test sparsity estimation."""
        X = np.zeros((100, 10))
        X[:50, :5] = np.random.randn(50, 5)  # Set 50*5=250 non-zero values in 1000 total
        y = np.random.randint(0, 2, 100)
        profiler = DataProfiler()
        profile = profiler.profile_dataset(X, y)
        
        # Sparsity: fraction of zeros. We have 1000 - 250 = 750 zeros, so 0.75 sparsity
        assert 0.7 < profile["sparsity"] < 0.8
    
    def test_summary_string(self, iris_data):
        """Test summary string generation."""
        X, y = iris_data
        profiler = DataProfiler()
        profiler.profile_dataset(X, y)
        summary = profiler.summary_string()
        
        assert "DATASET PROFILE SUMMARY" in summary
        assert "Samples: 150" in summary
        assert "Features: 4" in summary
        assert "classification" in summary.lower()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
