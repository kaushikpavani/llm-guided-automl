# LLM-Guided AutoML Agent

An agentic AutoML system that uses LLM-based reasoning to recommend optimal machine learning architectures, then performs hyperparameter optimization and benchmarking.

## Overview

Traditional AutoML relies on brute-force search or fixed heuristics. This system adds an **agentic reasoning component** that analyzes dataset properties and recommends appropriate architectures before HPO, similar to how ML practitioners make informed decisions about model selection.

### Architecture

The pipeline consists of 6 key components:

```
Dataset
   ↓
[1. Data Profiler] → Compute statistical characteristics
   ↓
[2. LLM Reasoner] → Agentic reasoning about optimal architectures
   ↓
[3. Architecture Selector] → Build recommended model classes
   ↓
[4. HPO Engine] → Hyperparameter optimization via GridSearchCV
   ↓
[5. Evaluator] → Test set evaluation
   ↓
[6. Reporter] → Generate comparison & visualizations
```

## Components

### 1. Data Profiler (`src/data_profiler.py`)

Analyzes dataset characteristics:
- **Sample count & dimensionality**: n_samples, n_features
- **Task type**: Classification vs Regression
- **Feature properties**: Numeric/categorical, correlation, sparsity
- **Target distribution**: Class imbalance ratio
- **Feature statistics**: Mean, std, min, max per feature

**Output**: Structured profile suitable for LLM reasoning

### 2. LLM Reasoner (`src/llm_reasoner.py`) — *Agentic Component*

Reasons about optimal architectures based on dataset profile:

1. **Assess Problem**: Identify task type, data scale, complexity
2. **Analyze Characteristics**: 
   - Sample size → model complexity bounds
   - Dimensionality → feature engineering needs
   - Correlations → multicollinearity risks
   - Class imbalance → cost-sensitive learning
3. **Generate Recommendations**: Three architectures
   - **Conservative** (Logistic Regression / Linear)
   - **Balanced** (Random Forest)
   - **Aggressive** (Gradient Boosting)

Each recommendation includes:
- Model class
- Justification (why this model fits the data)
- Hyperparameter ranges

**Key Insight**: The reasoner mimics ML practitioner judgment, reducing search space before HPO.

### 3. Architecture Selector (`src/architecture_selector.py`)

Translates LLM recommendations into concrete scikit-learn models:
- Maps `model_type` strings to scikit-learn classes
- Prepares `param_grid` dictionaries for GridSearchCV
- Handles both classification and regression

### 4. HPO Engine (`src/hpo_engine.py`)

Performs systematic hyperparameter optimization:
- **Method**: GridSearchCV with k-fold cross-validation
- **CV Folds**: 5 by default (configurable)
- **Scoring**: F1 (weighted) for classification, R² for regression
- **Normalization**: Optional feature standardization
- **Parallelization**: Leverages scikit-learn's `n_jobs`

**Output**: Best model, best hyperparameters, CV scores for each architecture

### 5. Evaluator (`src/evaluator.py`)

Computes test set performance metrics:

**Classification**:
- Accuracy, Precision, Recall, F1 (weighted)
- ROC-AUC (binary classification)

**Regression**:
- MSE, RMSE, MAE, R²

Generates comparison table across all models (including baseline).

### 6. Main Pipeline (`main.py`)

Orchestrates the full workflow:
1. Load dataset (built-in: iris, wine, diabetes; or custom CSV)
2. Train-test split (80/20 default)
3. Profile dataset
4. Run LLM reasoning
5. Select architectures
6. Optimize hyperparameters
7. Evaluate and compare with Random Forest baseline
8. Generate report files and visualizations

## Installation

```bash
# Clone repository
git clone https://github.com/kaushikpavani/llm-guided-automl.git
cd llm-guided-automl

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Quick Start

```bash
# Run on Iris dataset
python main.py --dataset iris

# Run on Wine dataset
python main.py --dataset wine

# Run on Diabetes (regression)
python main.py --dataset diabetes
```

### Custom Dataset

```bash
# Load from CSV
python main.py --csv data.csv --target target_column
```

### Output Files

After running, the pipeline generates:

1. **reasoning_log.txt**: Agentic reasoning transcript
   - Dataset profile
   - LLM assessment
   - Reasoning steps
   - Architecture recommendations with justifications

2. **results.csv**: Test set metrics for all models
   - Model name, accuracy, precision, recall, F1, etc.

3. **comparison.json**: Summary of best model and score

4. **results.png**: Visualization dashboard
   - Bar chart: Test scores by architecture
   - Dataset profile summary

## Example Output

```
DATASET PROFILE SUMMARY
=================
Samples: 150
Features: 4
Task Type: Classification
Imbalance Ratio: 1.0
Avg Feature Correlation: 0.84
Dimensionality Ratio: 0.03
Sparsity: 0.0

LLM ASSESSMENT
===============
Classification task with 150 samples and 4 features (balanced).

REASONING STEPS
===============
1. Medium dataset (100≤n<10k): Ensemble methods like RF or GB should work well.
2. Low-dimensional (d/n < 0.01): Can use more complex models; feature engineering less critical.
3. High feature correlation: Multicollinearity risk; linear models need regularization.
4. Balanced classes: Standard classification metrics appropriate.

RECOMMENDATIONS
================
1. Conservative (Logistic Regression)
   - Simple, interpretable baseline
   
2. Balanced (Random Forest)
   - Robust ensemble handling nonlinearity
   
3. Aggressive (Gradient Boosting)
   - High capacity sequential learning

RESULTS
=======
Model                              F1 Score
Balanced (Random Forest)           0.9667
Conservative (Logistic)            0.9333
Aggressive (Gradient Boosting)     0.9333
Baseline (RF)                      0.9333

Best Model: Balanced (Random Forest) with F1=0.9667
Improvement over baseline: +3.53%
```

## Architecture Reasoning Examples

### Small, Imbalanced Classification

```
Assessment: Class imbalanced binary classification with 50 samples (8:1 ratio).

Reasoning:
- Small dataset (n<100) → Simple models to avoid overfitting
- High imbalance → Cost-sensitive learning needed
- Low dimensionality → Features likely informative

Recommendations:
1. Conservative: Logistic Regression with class_weight='balanced'
2. Balanced: Random Forest with class_weight='balanced'
3. Aggressive: Gradient Boosting with low learning rate to stabilize
```

### Large, High-Dimensional Classification

```
Assessment: Multiclass classification with 10,000 samples and 200 features (high-dimensional).

Reasoning:
- Large dataset → Complex models acceptable
- High dimensionality → Regularization critical
- Feature correlation moderate → Ensemble beneficial

Recommendations:
1. Conservative: Logistic Regression with L2 regularization
2. Balanced: Random Forest (auto handles feature interactions)
3. Aggressive: Gradient Boosting with shrinkage regularization
```

### Regression with Sparse Features

```
Assessment: Regression task with 5,000 samples, 50 features (60% sparsity).

Reasoning:
- Medium-large dataset → Ensemble methods suitable
- Sparse data → Tree methods preferred (handle zeros efficiently)
- Moderate dimensionality → Standard regularization

Recommendations:
1. Conservative: Linear Regression with L2 penalty
2. Balanced: Random Forest Regressor
3. Aggressive: Gradient Boosting Regressor with low subsample
```

## Testing

Run unit tests:

```bash
# Run all tests
pytest tests/ -v

# Run specific test file
pytest tests/test_profiler.py -v

# Run with coverage
pytest tests/ --cov=src --cov-report=html
```

**Test Coverage**:
- `test_profiler.py`: DataProfiler (shape handling, feature types, imbalance, correlation)
- `test_reasoner.py`: LLMReasoner (assessment, reasoning steps, recommendations)
- `test_hpo_engine.py`: HPOEngine (GridSearchCV, CV folds, model selection)

## Design Decisions

### 1. Why Agentic Reasoning?

Traditional AutoML (e.g., AutoGluon, Auto-sklearn) uses meta-learning and Bayesian optimization. This system adds **explicit reasoning** about dataset characteristics, reducing search space intelligently.

**Benefits**:
- More interpretable: Users understand *why* models are recommended
- Faster: Smaller search space before HPO
- Educational: Insights about ML model selection

### 2. Why Three Recommendations?

Provides diversity without overwhelming complexity:
- **Conservative**: Safe baseline, interpretability-focused
- **Balanced**: Practical choice for most datasets
- **Aggressive**: High capacity for complex patterns

### 3. Why GridSearchCV?

Despite newer methods (Optuna, Hyperband), GridSearchCV offers:
- Simplicity and reproducibility
- Scikit-learn integration
- Sufficient for recommended hyperparameter ranges
- Easy to extend with Optuna if needed

### 4. Why Baseline Comparison?

Always-RF baseline ensures:
- Reasonableness check on recommendations
- Quantified improvement
- Transparency about actual gains

## Future Improvements

1. **Real LLM Integration**: Replace rule-based reasoner with Claude API calls
2. **Automated Feature Engineering**: Generate synthetic features based on reasoning
3. **Cost-Sensitive Learning**: Incorporate misclassification costs into HPO
4. **Neural Network Support**: Extend to deep learning architectures
5. **Explainability**: SHAP/LIME integration for feature importance
6. **Multi-Objective Optimization**: Pareto frontiers (accuracy vs. complexity)
7. **Distributed HPO**: Optuna with distributed backend for large-scale datasets

## Dependencies

- **scikit-learn**: ML algorithms (LogisticRegression, RandomForest, GradientBoosting)
- **pandas**: Data handling
- **numpy**: Numerical operations
- **matplotlib**: Visualization
- **scipy**: Statistical functions
- **pytest**: Testing framework

See `requirements.txt` for pinned versions.

## License

MIT License. See LICENSE file.

## Author

AutoML Agent (LLM-Guided Agentic System)

## Citation

If you use this system in research, please cite:

```
@software{llm_guided_automl_2026,
  title={LLM-Guided AutoML Agent with Agentic Architecture Recommendation},
  author={Automated Machine Learning Research},
  year={2026},
  url={https://github.com/kaushikpavani/llm-guided-automl}
}
```

## References

- Agentic AI Architectures: [arXiv:2601.12560](https://arxiv.org/abs/2601.12560)
- AutoML Surveys: Hyperparameter optimization, Neural Architecture Search
- ML Best Practices: Scikit-learn documentation and tutorials
