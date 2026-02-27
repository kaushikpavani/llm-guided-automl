#!/usr/bin/env python
"""LLM-Guided AutoML Agent: End-to-end pipeline.

This script demonstrates the agentic AutoML workflow:
1. Profile a dataset (statistical characteristics)
2. Use LLM-based reasoning to recommend optimal architectures
3. Perform hyperparameter optimization on recommended models
4. Compare with baseline (always-RF) approach
5. Report results and reasoning

Example usage:
    python main.py --dataset iris
    python main.py --dataset wine
    python main.py --dataset diabetes
    python main.py --csv data.csv --target target_column
"""

import argparse
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Tuple

from sklearn.datasets import load_iris, load_wine, load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from src.data_profiler import DataProfiler
from src.llm_reasoner import LLMReasoner
from src.architecture_selector import ArchitectureSelector
from src.hpo_engine import HPOEngine
from src.evaluator import Evaluator


def load_dataset(dataset_name: str = "iris", csv_path: str = None, target_col: str = None) -> Tuple:
    """Load a benchmark dataset or CSV.
    
    Args:
        dataset_name: One of "iris", "wine", "diabetes".
        csv_path: Path to CSV file (overrides dataset_name).
        target_col: Name of target column (for CSV only).
        
    Returns:
        Tuple of (X, y, task_type, name).
    """
    if csv_path:
        df = pd.read_csv(csv_path)
        if target_col is None:
            raise ValueError("target_col required for CSV data")
        y = df[target_col].values
        X = df.drop(columns=[target_col]).values
        
        # Infer task type
        unique_classes = len(np.unique(y))
        task_type = "classification" if unique_classes <= 20 else "regression"
        
        return X, y, task_type, Path(csv_path).stem
    
    if dataset_name == "iris":
        iris = load_iris()
        X, y = iris.data, iris.target
        return X, y, "classification", "Iris"
    
    elif dataset_name == "wine":
        wine = load_wine()
        X, y = wine.data, wine.target
        return X, y, "classification", "Wine"
    
    elif dataset_name == "diabetes":
        diabetes = load_diabetes()
        X, y = diabetes.data, diabetes.target
        return X, y, "regression", "Diabetes"
    
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")


def main(
    dataset: str = "iris",
    csv_path: str = None,
    target_col: str = None,
    random_state: int = 42,
    test_size: float = 0.2,
) -> None:
    """Run the full LLM-Guided AutoML pipeline.
    
    Args:
        dataset: Dataset name (iris, wine, diabetes).
        csv_path: Path to CSV (optional).
        target_col: Target column name (for CSV).
        random_state: Random seed.
        test_size: Train-test split ratio.
    """
    
    print("\n" + "=" * 80)
    print("LLM-GUIDED AUTOML AGENT")
    print("=" * 80)
    
    # ==== STEP 1: Load Data ====
    print("\n[STEP 1] Loading dataset...")
    X, y, task_type, dataset_name = load_dataset(dataset, csv_path, target_col)
    print(f"Loaded {dataset_name}: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"Task type: {task_type}")
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y if task_type == "classification" else None,
    )
    print(f"Train set: {X_train.shape}, Test set: {X_test.shape}")
    
    # ==== STEP 2: Profile Dataset ====
    print("\n[STEP 2] Profiling dataset...")
    profiler = DataProfiler(random_state=random_state)
    profile = profiler.profile_dataset(X_train, y_train)
    print(profiler.summary_string())
    
    # ==== STEP 3: LLM Reasoning (Agentic Component) ====
    print("\n[STEP 3] LLM-based reasoning for architecture recommendation...")
    reasoner = LLMReasoner(use_mock=True)
    reasoning_result = reasoner.reason(profile)
    
    print("\n[REASONING ASSESSMENT]")
    print(reasoning_result["assessment"])
    
    print("\n[REASONING STEPS]")
    for i, step in enumerate(reasoning_result["reasoning_steps"], 1):
        print(f"  {i}. {step}")
    
    print("\n[ARCHITECTURE RECOMMENDATIONS]")
    for rec in reasoning_result["recommendations"]:
        print(f"\n{rec['priority']}. {rec['name']}")
        print(f"   Model: {rec['model_type']}")
        print(f"   Justification: {rec['justification']}")
    
    # ==== STEP 4: Architecture Selection ====
    print("\n[STEP 4] Selecting recommended architectures...")
    selector = ArchitectureSelector(task_type=task_type)
    architectures = selector.select_architectures(reasoning_result["recommendations"])
    print(selector.summary())
    
    # ==== STEP 5: Hyperparameter Optimization ====
    print("\n[STEP 5] Hyperparameter optimization...")
    hpo = HPOEngine(task_type=task_type, cv_folds=5, random_state=random_state, n_jobs=-1)
    hpo_results = hpo.optimize(X_train, y_train, architectures, normalize=True)
    print(hpo.summary())
    
    # ==== STEP 6: Evaluate on Test Set ====
    print("\n[STEP 6] Evaluating on test set...")
    evaluator = Evaluator(task_type=task_type)
    test_results = []
    
    for result in hpo_results:
        if result.get("status") == "success":
            eval_result = evaluator.evaluate(
                result["best_model"],
                X_test,
                y_test,
                model_name=result["name"],
            )
            test_results.append(eval_result)
    
    # ==== STEP 7: Baseline Comparison ====
    print("\n[STEP 7] Training baseline model (always Random Forest)...")
    if task_type == "classification":
        baseline_model = RandomForestClassifier(
            n_estimators=100,
            max_depth=20,
            random_state=random_state,
        )
    else:
        baseline_model = RandomForestRegressor(
            n_estimators=100,
            max_depth=20,
            random_state=random_state,
        )
    
    baseline_model.fit(X_train, y_train)
    baseline_result = evaluator.evaluate(baseline_model, X_test, y_test, model_name="Baseline (RF)")
    test_results.append(baseline_result)
    
    # ==== STEP 8: Results & Comparison ====
    print("\n[STEP 8] Results Summary")
    comparison = evaluator.compare_models(test_results)
    print(evaluator.summary_table(test_results))
    
    # ==== STEP 9: Generate Report Files ====
    print("\n[STEP 9] Generating report files...")
    
    # Save reasoning log
    reasoning_log_path = "reasoning_log.txt"
    with open(reasoning_log_path, "w") as f:
        f.write("=" * 80 + "\n")
        f.write("LLM-GUIDED AUTOML AGENT - REASONING LOG\n")
        f.write("=" * 80 + "\n\n")
        
        f.write("DATASET PROFILE\n")
        f.write(profiler.summary_string())
        f.write("\n\n")
        
        f.write("LLM ASSESSMENT\n")
        f.write(reasoning_result["assessment"])
        f.write("\n\n")
        
        f.write("REASONING STEPS\n")
        for i, step in enumerate(reasoning_result["reasoning_steps"], 1):
            f.write(f"{i}. {step}\n")
        f.write("\n\n")
        
        f.write("ARCHITECTURE RECOMMENDATIONS\n")
        for rec in reasoning_result["recommendations"]:
            f.write(f"\n{rec['priority']}. {rec['name']}\n")
            f.write(f"   Model: {rec['model_type']}\n")
            f.write(f"   Justification: {rec['justification']}\n")
            f.write(f"   Hyperparams: {rec['hyperparams']}\n")
    
    print(f"✓ Saved reasoning log to {reasoning_log_path}")
    
    # Save results CSV
    results_csv = "results.csv"
    results_df = pd.DataFrame(test_results)
    results_df.to_csv(results_csv, index=False)
    print(f"✓ Saved results to {results_csv}")
    
    # Save comparison JSON
    comparison_json = "comparison.json"
    with open(comparison_json, "w") as f:
        # Make JSON serializable
        comparison_serializable = {
            "num_models": comparison["num_models"],
            "best_model": comparison["best_model"],
            "best_score": float(comparison["best_score"]),
        }
        json.dump(comparison_serializable, f, indent=2)
    print(f"✓ Saved comparison to {comparison_json}")
    
    # ==== STEP 10: Visualization ====
    print("\n[STEP 10] Generating visualizations...")
    
    # Determine metric key
    if task_type == "classification":
        metric_key = "f1"
        ylabel = "F1 Score"
    else:
        metric_key = "r2"
        ylabel = "R² Score"
    
    # Bar chart of test scores
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Test scores
    model_names = [r["model_name"] for r in test_results]
    test_scores = [r.get(metric_key, 0.0) for r in test_results]
    
    colors = ["#2ecc71" if name.startswith("Conservative") else 
              "#3498db" if name.startswith("Balanced") else
              "#e74c3c" if name.startswith("Aggressive") else
              "#95a5a6" for name in model_names]
    
    ax1.bar(range(len(model_names)), test_scores, color=colors, alpha=0.7)
    ax1.set_xticks(range(len(model_names)))
    ax1.set_xticklabels([name.split("(")[0].strip() for name in model_names], rotation=45, ha="right")
    ax1.set_ylabel(ylabel)
    ax1.set_title("Test Set Performance by Architecture")
    ax1.grid(axis="y", alpha=0.3)
    
    # Add baseline reference line
    baseline_score = baseline_result.get(metric_key, 0.0)
    ax1.axhline(y=baseline_score, color="red", linestyle="--", label="Baseline", linewidth=2)
    ax1.legend()
    
    # Profile radar (if classification)
    if task_type == "classification":
        ax2.axis("off")
        profile_text = (
            "Dataset Profile Summary:\n\n"
            f"Samples: {profile['n_samples']}\n"
            f"Features: {profile['n_features']}\n"
            f"Classes: {profile['unique_classes']}\n"
            f"Imbalance Ratio: {profile['imbalance_ratio']:.2f}\n"
            f"Avg Feature Correlation: {profile['avg_feature_correlation']:.3f}\n"
            f"Dimensionality Ratio: {profile['dimensionality_ratio']:.4f}\n"
            f"Sparsity: {profile['sparsity']:.3f}\n"
        )
        ax2.text(0.1, 0.5, profile_text, fontsize=11, verticalalignment="center", family="monospace")
        ax2.set_title("Dataset Characteristics")
    else:
        # For regression, show all metrics of best model
        best_idx = np.argmax(test_scores[:-1])  # Exclude baseline
        best_result = test_results[best_idx]
        
        metrics_text = f"Best LLM-Guided Model: {best_result['model_name']}\n\n"
        for key, val in best_result.items():
            if isinstance(val, float):
                metrics_text += f"{key}: {val:.4f}\n"
        
        ax2.axis("off")
        ax2.text(0.1, 0.5, metrics_text, fontsize=11, verticalalignment="center", family="monospace")
        ax2.set_title("Best LLM-Guided Architecture")
    
    plt.tight_layout()
    plt.savefig("results.png", dpi=150, bbox_inches="tight")
    print(f"✓ Saved visualization to results.png")
    
    # ==== FINAL REPORT ====
    print("\n" + "=" * 80)
    print("FINAL REPORT")
    print("=" * 80)
    print(f"\nBest Model: {comparison['best_model']}")
    print(f"Best Score ({metric_key}): {comparison['best_score']:.4f}")
    print(f"Baseline Score: {baseline_score:.4f}")
    
    if comparison['best_score'] > baseline_score:
        improvement = (comparison['best_score'] - baseline_score) / baseline_score * 100
        print(f"Improvement over baseline: +{improvement:.2f}%")
    else:
        print(f"Baseline remains competitive")
    
    print("\nFiles generated:")
    print(f"  - reasoning_log.txt (agentic reasoning transcript)")
    print(f"  - results.csv (test set metrics)")
    print(f"  - comparison.json (summary comparison)")
    print(f"  - results.png (visualization)")
    
    print("\n" + "=" * 80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="LLM-Guided AutoML Agent with Agentic Architecture Selection"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="iris",
        choices=["iris", "wine", "diabetes"],
        help="Built-in dataset to use",
    )
    parser.add_argument(
        "--csv",
        type=str,
        default=None,
        help="Path to CSV file (overrides --dataset)",
    )
    parser.add_argument(
        "--target",
        type=str,
        default=None,
        help="Target column name (required if --csv is used)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed",
    )
    
    args = parser.parse_args()
    
    main(
        dataset=args.dataset,
        csv_path=args.csv,
        target_col=args.target,
        random_state=args.seed,
    )
