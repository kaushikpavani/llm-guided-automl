"""LLM-based reasoner for architecture recommendation (agentic component)."""

from typing import Dict, Any, List
import json


class LLMReasoner:
    """Agentic LLM reasoner for AutoML architecture selection.
    
    This component mimics LLM reasoning about optimal ML architectures
    based on dataset characteristics. In production, this would call
    a real LLM API (Claude, GPT-4, etc.); here we use heuristic rules
    to simulate reasoning.
    
    The agentic pattern:
    1. Receive structured dataset profile
    2. Reason about problem properties
    3. Recommend architectures with justification
    4. Suggest hyperparameter ranges
    """
    
    def __init__(self, use_mock: bool = True) -> None:
        """Initialize reasoner.
        
        Args:
            use_mock: If True, use rule-based reasoning. If False,
                      would call real LLM (not implemented).
        """
        self.use_mock = use_mock
        self.reasoning_log: List[str] = []
    
    def reason(self, profile: Dict[str, Any]) -> Dict[str, Any]:
        """Reason about optimal architectures for given dataset.
        
        Args:
            profile: Output from DataProfiler.profile_dataset().
            
        Returns:
            Dictionary with:
            {
                "assessment": str,
                "reasoning_steps": list,
                "recommendations": [
                    {
                        "name": str,
                        "model_type": str,
                        "justification": str,
                        "hyperparams": dict,
                        "priority": int (1=highest)
                    },
                    ...
                ]
            }
        """
        self.reasoning_log = []
        
        # Step 1: Assess problem
        assessment = self._assess_problem(profile)
        self.reasoning_log.append(f"Assessment: {assessment}")
        
        # Step 2: Reason about data characteristics
        reasoning_steps = self._reason_about_characteristics(profile)
        
        # Step 3: Generate recommendations based on reasoning
        recommendations = self._generate_recommendations(profile, reasoning_steps)
        
        result = {
            "assessment": assessment,
            "reasoning_steps": reasoning_steps,
            "recommendations": recommendations,
            "reasoning_log": self.reasoning_log,
        }
        
        return result
    
    def _assess_problem(self, profile: Dict[str, Any]) -> str:
        """Assess the problem type and characteristics.
        
        Args:
            profile: Dataset profile.
            
        Returns:
            Assessment string.
        """
        n_samples = profile.get("n_samples", 0)
        n_features = profile.get("n_features", 0)
        task_type = profile.get("task_type", "unknown")
        imbalance_ratio = profile.get("imbalance_ratio", 1.0)
        
        parts = [f"{task_type.title()} task"]
        parts.append(f"with {n_samples} samples and {n_features} features")
        
        if imbalance_ratio > 2.0:
            parts.append("(imbalanced)")
        
        if n_features > n_samples / 2:
            parts.append("(high-dimensional)")
        
        return ", ".join(parts) + "."
    
    def _reason_about_characteristics(self, profile: Dict[str, Any]) -> List[str]:
        """Reason through dataset characteristics.
        
        Args:
            profile: Dataset profile.
            
        Returns:
            List of reasoning steps (strings).
        """
        steps = []
        
        n_samples = profile.get("n_samples", 0)
        n_features = profile.get("n_features", 0)
        task_type = profile.get("task_type", "unknown")
        imbalance_ratio = profile.get("imbalance_ratio", 1.0)
        dimensionality_ratio = profile.get("dimensionality_ratio", 0.0)
        avg_corr = profile.get("avg_feature_correlation", 0.0)
        sparsity = profile.get("sparsity", 0.0)
        
        # Sample size reasoning
        if n_samples < 100:
            steps.append("Small dataset (n<100): Favor simple models to avoid overfitting.")
        elif n_samples < 10000:
            steps.append("Medium dataset (100≤n<10k): Ensemble methods like RF or GB should work well.")
        else:
            steps.append("Large dataset (n≥10k): Can afford complex models; boosting and deep learning viable.")
        
        # Feature count reasoning
        if dimensionality_ratio > 0.5:
            steps.append("High-dimensional (d/n > 0.5): Regularization critical; consider L2/L1 penalties.")
        elif dimensionality_ratio < 0.01:
            steps.append("Low-dimensional (d/n < 0.01): Can use more complex models; feature engineering less critical.")
        else:
            steps.append("Moderate dimensionality: Standard feature engineering and regularization apply.")
        
        # Correlation reasoning
        if avg_corr > 0.5:
            steps.append("High feature correlation: Multicollinearity risk; linear models need regularization.")
        elif avg_corr < 0.1:
            steps.append("Low feature correlation: Features appear independent; nonlinear models may help.")
        else:
            steps.append("Moderate feature correlation: Standard ML assumptions hold.")
        
        # Class imbalance reasoning
        if task_type == "classification":
            if imbalance_ratio > 10.0:
                steps.append("Severe class imbalance: Use cost-sensitive learning or resampling.")
            elif imbalance_ratio > 2.0:
                steps.append("Moderate class imbalance: Tune decision threshold or use weighted models.")
            else:
                steps.append("Balanced classes: Standard classification metrics appropriate.")
        
        # Sparsity reasoning
        if sparsity > 0.5:
            steps.append("High sparsity (>50% zeros): Tree-based methods preferred (better for sparse data).")
        
        return steps
    
    def _generate_recommendations(
        self,
        profile: Dict[str, Any],
        reasoning_steps: List[str],
    ) -> List[Dict[str, Any]]:
        """Generate three architecture recommendations.
        
        Args:
            profile: Dataset profile.
            reasoning_steps: Reasoning steps computed above.
            
        Returns:
            List of 3 recommendation dictionaries.
        """
        n_samples = profile.get("n_samples", 0)
        n_features = profile.get("n_features", 0)
        task_type = profile.get("task_type", "classification")
        imbalance_ratio = profile.get("imbalance_ratio", 1.0)
        
        recommendations = []
        
        # CONSERVATIVE: Logistic Regression / Linear Regression
        if task_type == "classification":
            conservative = {
                "name": "Conservative (Logistic Regression)",
                "model_type": "LogisticRegression",
                "priority": 1,
                "justification": "Simple, interpretable, and unlikely to overfit. Good baseline for all problems.",
                "hyperparams": {
                    "C": [0.001, 0.01, 0.1, 1.0, 10.0],
                    "penalty": ["l2"],
                    "solver": ["lbfgs"],
                    "max_iter": [1000],
                },
            }
        else:
            conservative = {
                "name": "Conservative (Linear Regression)",
                "model_type": "LinearRegression",
                "priority": 1,
                "justification": "Simple baseline with minimal hyperparameters. Fast and interpretable.",
                "hyperparams": {
                    "fit_intercept": [True],
                },
            }
        
        recommendations.append(conservative)
        
        # BALANCED: Random Forest
        balanced = {
            "name": "Balanced (Random Forest)",
            "model_type": "RandomForest",
            "priority": 2,
            "justification": "Robust ensemble method. Handles nonlinearity and feature interactions. Less prone to overfitting than single trees.",
            "hyperparams": {
                "n_estimators": [50, 100, 200],
                "max_depth": [5, 10, 20, None],
                "min_samples_split": [2, 5, 10],
                "min_samples_leaf": [1, 2, 4],
            },
        }
        recommendations.append(balanced)
        
        # AGGRESSIVE: Gradient Boosting
        # Tune based on dataset size
        if n_samples < 10000:
            learning_rates = [0.01, 0.05, 0.1]
            n_estimators_range = [50, 100, 200]
        else:
            learning_rates = [0.001, 0.01, 0.05]
            n_estimators_range = [100, 200, 300]
        
        aggressive = {
            "name": "Aggressive (Gradient Boosting)",
            "model_type": "GradientBoosting",
            "priority": 3,
            "justification": "Sequential ensemble learning. High capacity for capturing complex patterns. Requires careful tuning to avoid overfitting.",
            "hyperparams": {
                "n_estimators": n_estimators_range,
                "learning_rate": learning_rates,
                "max_depth": [3, 5, 7],
                "min_samples_split": [2, 5, 10],
                "subsample": [0.8, 1.0],
            },
        }
        recommendations.append(aggressive)
        
        return recommendations
    
    def get_reasoning_transcript(self) -> str:
        """Get human-readable reasoning transcript.
        
        Returns:
            Formatted reasoning log.
        """
        return "\n".join(self.reasoning_log)
