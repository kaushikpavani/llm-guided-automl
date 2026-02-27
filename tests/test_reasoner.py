"""Unit tests for LLMReasoner."""

import pytest
from src.llm_reasoner import LLMReasoner
from src.data_profiler import DataProfiler
import numpy as np


class TestLLMReasoner:
    """Tests for LLMReasoner class."""
    
    @pytest.fixture
    def sample_profile(self):
        """Create a sample profile."""
        return {
            "n_samples": 1000,
            "n_features": 10,
            "task_type": "classification",
            "unique_classes": 3,
            "class_distribution": {"0": 400, "1": 300, "2": 300},
            "imbalance_ratio": 1.33,
            "avg_feature_correlation": 0.15,
            "dimensionality_ratio": 0.01,
            "sparsity": 0.1,
            "feature_names": [f"feature_{i}" for i in range(10)],
        }
    
    def test_reasoner_initialization(self):
        """Test reasoner can be initialized."""
        reasoner = LLMReasoner(use_mock=True)
        assert reasoner.use_mock is True
    
    def test_reason_returns_dict(self, sample_profile):
        """Test that reason() returns a dictionary."""
        reasoner = LLMReasoner()
        result = reasoner.reason(sample_profile)
        
        assert isinstance(result, dict)
        assert "assessment" in result
        assert "reasoning_steps" in result
        assert "recommendations" in result
    
    def test_assessment_present(self, sample_profile):
        """Test that assessment is generated."""
        reasoner = LLMReasoner()
        result = reasoner.reason(sample_profile)
        
        assessment = result["assessment"]
        assert isinstance(assessment, str)
        assert len(assessment) > 0
        assert "classification" in assessment.lower()
    
    def test_reasoning_steps(self, sample_profile):
        """Test that reasoning steps are generated."""
        reasoner = LLMReasoner()
        result = reasoner.reason(sample_profile)
        
        steps = result["reasoning_steps"]
        assert isinstance(steps, list)
        assert len(steps) > 0
        assert all(isinstance(step, str) for step in steps)
    
    def test_three_recommendations(self, sample_profile):
        """Test that exactly 3 recommendations are provided."""
        reasoner = LLMReasoner()
        result = reasoner.reason(sample_profile)
        
        recommendations = result["recommendations"]
        assert len(recommendations) == 3
    
    def test_recommendation_structure(self, sample_profile):
        """Test that recommendations have required fields."""
        reasoner = LLMReasoner()
        result = reasoner.reason(sample_profile)
        
        for rec in result["recommendations"]:
            assert "name" in rec
            assert "model_type" in rec
            assert "priority" in rec
            assert "justification" in rec
            assert "hyperparams" in rec
    
    def test_priorities_unique(self, sample_profile):
        """Test that recommendations have unique priorities."""
        reasoner = LLMReasoner()
        result = reasoner.reason(sample_profile)
        
        priorities = [rec["priority"] for rec in result["recommendations"]]
        assert len(set(priorities)) == 3
        assert sorted(priorities) == [1, 2, 3]
    
    def test_model_types_valid(self, sample_profile):
        """Test that model types are valid."""
        reasoner = LLMReasoner()
        result = reasoner.reason(sample_profile)
        
        valid_types = {
            "LogisticRegression",
            "LinearRegression",
            "RandomForest",
            "GradientBoosting",
        }
        
        for rec in result["recommendations"]:
            assert rec["model_type"] in valid_types
    
    def test_hyperparams_are_dicts(self, sample_profile):
        """Test that hyperparams are dictionaries."""
        reasoner = LLMReasoner()
        result = reasoner.reason(sample_profile)
        
        for rec in result["recommendations"]:
            assert isinstance(rec["hyperparams"], dict)
            assert len(rec["hyperparams"]) > 0
    
    def test_regression_task(self):
        """Test reasoning for regression task."""
        profile = {
            "n_samples": 500,
            "n_features": 8,
            "task_type": "regression",
            "unique_classes": None,
            "class_distribution": {},
            "imbalance_ratio": 1.0,
            "avg_feature_correlation": 0.2,
            "dimensionality_ratio": 0.02,
            "sparsity": 0.05,
            "feature_names": [f"feature_{i}" for i in range(8)],
        }
        
        reasoner = LLMReasoner()
        result = reasoner.reason(profile)
        
        # Should recommend regression models
        model_types = [rec["model_type"] for rec in result["recommendations"]]
        assert "LinearRegression" in model_types or "RandomForest" in model_types
    
    def test_reasoning_log(self, sample_profile):
        """Test that reasoning log is available."""
        reasoner = LLMReasoner()
        result = reasoner.reason(sample_profile)
        
        assert "reasoning_log" in result
        assert isinstance(result["reasoning_log"], list)
        assert len(result["reasoning_log"]) > 0
    
    def test_transcript(self, sample_profile):
        """Test transcript generation."""
        reasoner = LLMReasoner()
        reasoner.reason(sample_profile)
        
        transcript = reasoner.get_reasoning_transcript()
        assert isinstance(transcript, str)
        assert len(transcript) > 0
    
    def test_high_dimensional_data(self):
        """Test reasoning for high-dimensional data."""
        profile = {
            "n_samples": 100,
            "n_features": 200,  # High-dimensional
            "task_type": "classification",
            "unique_classes": 2,
            "class_distribution": {"0": 50, "1": 50},
            "imbalance_ratio": 1.0,
            "avg_feature_correlation": 0.3,
            "dimensionality_ratio": 2.0,  # d/n > 0.5
            "sparsity": 0.2,
            "feature_names": [f"feature_{i}" for i in range(200)],
        }
        
        reasoner = LLMReasoner()
        result = reasoner.reason(profile)
        
        # Should mention regularization in steps
        steps_text = " ".join(result["reasoning_steps"]).lower()
        assert "regularization" in steps_text or "high-dimensional" in steps_text
    
    def test_imbalanced_data(self):
        """Test reasoning for imbalanced data."""
        profile = {
            "n_samples": 1000,
            "n_features": 5,
            "task_type": "classification",
            "unique_classes": 2,
            "class_distribution": {"0": 950, "1": 50},  # Severely imbalanced
            "imbalance_ratio": 19.0,
            "avg_feature_correlation": 0.05,
            "dimensionality_ratio": 0.005,
            "sparsity": 0.0,
            "feature_names": [f"feature_{i}" for i in range(5)],
        }
        
        reasoner = LLMReasoner()
        result = reasoner.reason(profile)
        
        # Should mention class imbalance
        steps_text = " ".join(result["reasoning_steps"]).lower()
        assert "imbalance" in steps_text or "class" in steps_text


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
