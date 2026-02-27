"""Architecture selector to instantiate recommended models."""

from typing import Dict, Any, List, Tuple
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor


class ArchitectureSelector:
    """Builds model instances from LLM recommendations.
    
    Translates agentic recommendations into concrete scikit-learn
    model classes with associated hyperparameter search spaces.
    """
    
    def __init__(self, task_type: str = "classification") -> None:
        """Initialize selector.
        
        Args:
            task_type: "classification" or "regression".
            
        Raises:
            ValueError: If task_type is invalid.
        """
        if task_type not in ["classification", "regression"]:
            raise ValueError(f"task_type must be 'classification' or 'regression', got {task_type}")
        
        self.task_type = task_type
        self.architectures: List[Dict[str, Any]] = []
    
    def select_architectures(self, recommendations: List[Dict[str, Any]]) -> List[Tuple]:
        """Convert recommendations to (model_class, param_grid) tuples.
        
        Args:
            recommendations: List of recommendation dicts from LLMReasoner.
            
        Returns:
            List of (model_class, param_grid, name) tuples ready for HPO.
        """
        architectures = []
        
        for rec in recommendations:
            model_type = rec.get("model_type")
            hyperparams = rec.get("hyperparams", {})
            name = rec.get("name", "Unknown")
            
            model_class = self._get_model_class(model_type)
            
            if model_class is not None:
                architectures.append((model_class, hyperparams, name))
        
        self.architectures = architectures
        return architectures
    
    def _get_model_class(self, model_type: str):
        """Get scikit-learn model class for given type.
        
        Args:
            model_type: Model type string from recommendation.
            
        Returns:
            Scikit-learn model class, or None if not recognized.
        """
        if self.task_type == "classification":
            mapping = {
                "LogisticRegression": LogisticRegression,
                "RandomForest": RandomForestClassifier,
                "GradientBoosting": GradientBoostingClassifier,
            }
        else:  # regression
            mapping = {
                "LinearRegression": LinearRegression,
                "RandomForest": RandomForestRegressor,
                "GradientBoosting": GradientBoostingRegressor,
            }
        
        return mapping.get(model_type)
    
    def get_architectures(self) -> List[Tuple]:
        """Get selected architectures.
        
        Returns:
            List of (model_class, param_grid, name) tuples.
        """
        return self.architectures
    
    def summary(self) -> str:
        """Get summary of selected architectures.
        
        Returns:
            Formatted string describing selected models.
        """
        lines = [
            "=" * 60,
            "SELECTED ARCHITECTURES",
            "=" * 60,
        ]
        
        for i, (model_cls, params, name) in enumerate(self.architectures, 1):
            lines.append(f"\n{i}. {name}")
            lines.append(f"   Model: {model_cls.__name__}")
            lines.append(f"   Hyperparameters:")
            for param, values in params.items():
                if isinstance(values, list):
                    if len(values) > 5:
                        lines.append(f"     - {param}: {len(values)} values (range: {min(values)} to {max(values)})")
                    else:
                        lines.append(f"     - {param}: {values}")
                else:
                    lines.append(f"     - {param}: {values}")
        
        lines.append("\n" + "=" * 60)
        
        return "\n".join(lines)
