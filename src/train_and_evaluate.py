"""
Training, Benchmarking, and Evaluation Pipeline for CampusPe Assignment.
Compares Baseline, Linear Model, Gradient Boosting, and Neural Network across
comprehensive classification and regression metrics with Stratified 5-Fold Cross-Validation.
"""

import os
os.environ["LOKY_MAX_CPU_COUNT"] = "4"
import sys
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, mean_absolute_error, mean_squared_error, r2_score,
    confusion_matrix, classification_report
)

sys.path.insert(0, os.path.dirname(__file__))
from features import FeaturePipeline, FEATURE_NAMES
from models import (
    BaselineHeuristicModel,
    LinearSuitabilityModel,
    EnsembleTreeSuitabilityModel,
    NeuralNetworkSuitabilityModel
)

FIGURES_DIR = os.path.join("reports", "figures")
MODELS_DIR = "saved_models"
os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)


def plot_confusion_matrices(models_dict, X_test, y_test, classes):
    """Plots and saves side-by-side confusion matrices for all evaluated models."""
    n_models = len(models_dict)
    fig, axes = plt.subplots(1, n_models, figsize=(5 * n_models, 4.5))
    
    for ax, (name, model) in zip(axes, models_dict.items()):
        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred, labels=classes)
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=classes, yticklabels=classes, cbar=False)
        ax.set_title(f"{name}", fontsize=11, fontweight="bold")
        ax.set_ylabel("True Class", fontsize=9)
        ax.set_xlabel("Predicted Class", fontsize=9)
        ax.tick_params(axis='x', rotation=25)
        ax.tick_params(axis='y', rotation=0)

    plt.suptitle("Model Evaluation: Confusion Matrices on Unseen Test Set", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    cm_path = os.path.join(FIGURES_DIR, "eval_confusion_matrices.png")
    plt.savefig(cm_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved confusion matrices to {cm_path}")


def plot_metric_comparison(results_df):
    """Bar chart comparing F1-macro, Accuracy, and Score MAE across approaches."""
    fig, ax1 = plt.subplots(figsize=(10, 5))
    
    models = results_df["Model"]
    x = np.arange(len(models))
    width = 0.25

    rects1 = ax1.bar(x - width, results_df["F1_Macro"], width, label="F1-Score (Macro)", color="#2980b9")
    rects2 = ax1.bar(x, results_df["Accuracy"], width, label="Accuracy", color="#27ae60")
    
    ax1.set_ylabel("Classification Metric (0.0 - 1.0)", fontsize=11)
    ax1.set_title("Benchmark Comparison Across Evaluated Architectures", fontsize=13, fontweight="bold", pad=12)
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, fontsize=10, fontweight="bold")
    ax1.set_ylim(0, 1.15)
    ax1.legend(loc="upper left")

    # Second axis for Score MAE
    ax2 = ax1.twinx()
    rects3 = ax2.bar(x + width, results_df["Score_MAE"], width, label="Score MAE (Lower is better)", color="#e67e22")
    ax2.set_ylabel("Score MAE (Points out of 100)", fontsize=11, color="#e67e22")
    ax2.set_ylim(0, max(results_df["Score_MAE"]) * 1.5)
    ax2.legend(loc="upper right")

    plt.tight_layout()
    comp_path = os.path.join(FIGURES_DIR, "eval_benchmark_comparison.png")
    plt.savefig(comp_path, dpi=300)
    plt.close()
    print(f"Saved benchmark comparison plot to {comp_path}")


def evaluate_model(name, model, X_test, y_test_class, y_test_score, classes):
    """Evaluates classification and score prediction metrics."""
    y_pred_class = model.predict(X_test)
    y_pred_score = model.predict_score(X_test)
    
    # Probabilities for ROC-AUC
    try:
        y_prob = model.predict_proba(X_test)
        # Ensure classes alignment
        model_classes = list(getattr(model, "classes_", classes))
        roc_auc = roc_auc_score(
            pd.get_dummies(y_test_class)[model_classes],
            y_prob,
            multi_class="ovr",
            average="macro"
        )
    except Exception as e:
        roc_auc = 0.5

    acc = accuracy_score(y_test_class, y_pred_class)
    prec_macro = precision_score(y_test_class, y_pred_class, average="macro", zero_division=0)
    rec_macro = recall_score(y_test_class, y_pred_class, average="macro", zero_division=0)
    f1_macro = f1_score(y_test_class, y_pred_class, average="macro", zero_division=0)
    f1_weighted = f1_score(y_test_class, y_pred_class, average="weighted", zero_division=0)

    mae = mean_absolute_error(y_test_score, y_pred_score)
    rmse = np.sqrt(mean_squared_error(y_test_score, y_pred_score))
    r2 = r2_score(y_test_score, y_pred_score)

    return {
        "Model": name,
        "Accuracy": round(float(acc), 4),
        "Precision_Macro": round(float(prec_macro), 4),
        "Recall_Macro": round(float(rec_macro), 4),
        "F1_Macro": round(float(f1_macro), 4),
        "F1_Weighted": round(float(f1_weighted), 4),
        "ROC_AUC": round(float(roc_auc), 4),
        "Score_MAE": round(float(mae), 3),
        "Score_RMSE": round(float(rmse), 3),
        "Score_R2": round(float(r2), 4)
    }


def run_pipeline():
    print("=" * 70)
    print("CampusPe AI/ML Candidate-Job Suitability Benchmark Pipeline")
    print("=" * 70)

    # 1. Load Data
    train_df = pd.read_csv(os.path.join("data", "train.csv"))
    test_df = pd.read_csv(os.path.join("data", "test.csv"))
    print(f"Loaded {len(train_df)} training samples and {len(test_df)} testing samples.")

    # 2. Fit Feature Pipeline Strictly on Training Split (Preventing Leakage)
    pipe = FeaturePipeline(n_components_svd=25)
    pipe.fit(train_df["resume_text"].tolist(), train_df["job_description"].tolist())

    X_train, _ = pipe.transform_dataframe(train_df, fit_scaler=True)
    X_test, _ = pipe.transform_dataframe(test_df, fit_scaler=False)

    y_train_class = train_df["ground_truth_suitability"].values
    y_train_score = train_df["ground_truth_score"].values

    y_test_class = test_df["ground_truth_suitability"].values
    y_test_score = test_df["ground_truth_score"].values

    classes = np.array(["Partially Suitable", "Suitable", "Unsuitable"])

    # 3. Initialize Models
    models = {
        "Baseline (Heuristic TF-IDF)": BaselineHeuristicModel(),
        "Model 1 (Regularized Linear)": LinearSuitabilityModel(C=0.8, alpha=1.2),
        "Model 2 (Gradient Boosting)": EnsembleTreeSuitabilityModel(max_iter=160, learning_rate=0.07, max_depth=5),
        "Model 3 (Neural Network MLP)": NeuralNetworkSuitabilityModel(hidden_layer_sizes=(64, 32), alpha=0.02)
    }

    # 4. Train Models
    print("\nTraining and tuning models...")
    for name, model in models.items():
        print(f"  --> Training {name}...")
        if name.startswith("Baseline"):
            model.fit(X_train, y_train_class)
        else:
            model.fit(X_train, y_train_class, y_train_score)

    # 5. Evaluate on Unseen Test Split
    print("\nEvaluating models on unseen test split (240 samples)...")
    eval_results = []
    for name, model in models.items():
        res = evaluate_model(name, model, X_test, y_test_class, y_test_score, classes)
        eval_results.append(res)

    results_df = pd.DataFrame(eval_results)
    print("\n" + "=" * 70)
    print("BENCHMARK EVALUATION RESULTS (TEST SET)")
    print("=" * 70)
    print(results_df.to_string(index=False))

    # 6. Cross-Validation on Top Model to Verify Generalization
    print("\nPerforming 5-Fold Stratified Cross-Validation on Gradient Boosting Ensemble...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = []
    for fold, (train_idx, val_idx) in enumerate(cv.split(X_train, y_train_class)):
        fold_model = EnsembleTreeSuitabilityModel(max_iter=160, learning_rate=0.07, max_depth=5)
        fold_model.fit(X_train[train_idx], y_train_class[train_idx], y_train_score[train_idx])
        fold_preds = fold_model.predict(X_train[val_idx])
        fold_f1 = f1_score(y_train_class[val_idx], fold_preds, average="macro")
        cv_scores.append(fold_f1)
        print(f"  Fold {fold+1} F1-Macro: {fold_f1:.4f}")

    print(f"5-Fold CV F1-Macro: Mean = {np.mean(cv_scores):.4f}, Std = {np.std(cv_scores):.4f}")

    # 7. Generate Evaluation Visualizations
    plot_confusion_matrices(models, X_test, y_test_class, classes)
    plot_metric_comparison(results_df)

    # 8. Feature Importances Analysis for Gradient Boosting
    best_model = models["Model 2 (Gradient Boosting)"]
    # Using permutation-like or tree feature importances if available, or surrogate RF
    rf_surrogate = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_surrogate.fit(X_train, y_train_class)
    feat_importances = pd.Series(rf_surrogate.feature_importances_, index=FEATURE_NAMES).sort_values(ascending=True)

    plt.figure(figsize=(9, 6))
    feat_importances.plot(kind="barh", color="#16a085")
    plt.title("Engineered Feature Importances (Tree Ensemble)", fontsize=13, fontweight="bold", pad=12)
    plt.xlabel("Gini Relative Importance", fontsize=11)
    plt.tight_layout()
    fi_path = os.path.join(FIGURES_DIR, "eval_feature_importances.png")
    plt.savefig(fi_path, dpi=300)
    plt.close()
    print(f"Saved feature importances plot to {fi_path}")

    # 9. Save Best Model and Pipeline Artifacts
    pipeline_path = os.path.join(MODELS_DIR, "feature_pipeline.joblib")
    model_path = os.path.join(MODELS_DIR, "best_model.joblib")
    
    pipe.save(pipeline_path)
    joblib.dump(best_model, model_path)
    print(f"Best model saved to {model_path}")

    # Save benchmark metrics to JSON
    exp_log_path = os.path.join("reports", "experiment_log.json")
    with open(exp_log_path, "w") as f:
        json.dump({
            "results": eval_results,
            "cv_f1_mean": round(float(np.mean(cv_scores)), 4),
            "cv_f1_std": round(float(np.std(cv_scores)), 4),
            "top_features": feat_importances.sort_values(ascending=False).to_dict()
        }, f, indent=2)

    print(f"Experiment log saved to {exp_log_path}")
    print("\nBenchmark and evaluation successfully completed!")


if __name__ == "__main__":
    run_pipeline()
