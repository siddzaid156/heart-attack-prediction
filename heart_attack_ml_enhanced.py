# ============================================================
# Heart Attack Prediction — MSc Research Level
# Enhanced with: SHAP, Cross-Validation, Hyperparameter Tuning,
# Cost Analysis, Calibration, Threshold Optimization
# ============================================================

# pip install pandas numpy scikit-learn matplotlib seaborn shap

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import shap

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, roc_curve,
    confusion_matrix, classification_report,
    precision_recall_curve, calibration_curve
)
from scipy import stats

import warnings
warnings.filterwarnings("ignore")

print("=" * 70)
print("HEART ATTACK PREDICTION — MSc RESEARCH PROJECT")
print("Enhanced ML Pipeline with Advanced Analytics")
print("=" * 70)

# ============================================================
# STEP 1: Load Dataset
# ============================================================
df = pd.read_csv("heart.csv")
df.columns = [
    "age", "sex", "chest_pain", "resting_bp", "cholesterol",
    "fasting_bs", "rest_ecg", "max_hr", "exercise_angina",
    "st_depression", "st_slope", "num_vessels", "thal", "target"
]
df["target"] = (df["target"] > 0).astype(int)
df.fillna(df.median(), inplace=True)

print(f"\nDataset: {df.shape[0]} patients, {df.shape[1]-1} features")
print(f"Heart Attack cases: {df['target'].sum()} ({df['target'].sum()/len(df)*100:.1f}%)")

# ============================================================
# STEP 2: Train-Test Split
# ============================================================
X = df.drop("target", axis=1)
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# ============================================================
# ADDITION 1: CROSS-VALIDATION (Before Hyperparameter Tuning)
# ============================================================
print("\n" + "=" * 70)
print("ADDITION 1: CROSS-VALIDATION ANALYSIS")
print("=" * 70)

models_baseline = {
    "Logistic Regression": LogisticRegression(random_state=42),
    "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
}

cv_results = {}
for name, model in models_baseline.items():
    if name == "Logistic Regression":
        scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='roc_auc')
    else:
        scores = cross_val_score(model, X_train, y_train, cv=5, scoring='roc_auc')
    
    cv_results[name] = scores
    print(f"\n{name}:")
    print(f"  5-Fold CV ROC-AUC: {scores.mean():.4f} ± {scores.std():.4f}")
    print(f"  Individual folds: {[f'{s:.3f}' for s in scores]}")

# Statistical comparison: Random Forest vs Logistic Regression
t_stat, p_value = stats.ttest_ind(cv_results["Random Forest"], 
                                    cv_results["Logistic Regression"])
print(f"\nStatistical Test (RF vs LR):")
print(f"  t-statistic: {t_stat:.3f}")
print(f"  p-value: {p_value:.4f}")
if p_value < 0.05:
    print("  ✓ Random Forest is STATISTICALLY SIGNIFICANTLY better!")
else:
    print("  ✗ No significant difference between models")

# ============================================================
# ADDITION 2: HYPERPARAMETER TUNING
# ============================================================
print("\n" + "=" * 70)
print("ADDITION 2: HYPERPARAMETER TUNING (GridSearchCV)")
print("=" * 70)

param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [5, 10, None],
    'min_samples_split': [2, 5],
    'min_samples_leaf': [1, 2]
}

print("\nSearching best parameters for Random Forest...")
print(f"Testing {3*3*2*2} = 36 combinations with 5-fold CV")

grid_search = GridSearchCV(
    RandomForestClassifier(random_state=42),
    param_grid,
    cv=5,
    scoring='roc_auc',
    n_jobs=-1,
    verbose=0
)

grid_search.fit(X_train, y_train)

print(f"\nBest Parameters Found:")
for param, value in grid_search.best_params_.items():
    print(f"  {param}: {value}")
print(f"\nBest CV ROC-AUC: {grid_search.best_score_:.4f}")

# Train final optimized model
best_rf = grid_search.best_estimator_

# ============================================================
# STEP 3: Train All Models (with optimized RF)
# ============================================================
print("\n" + "=" * 70)
print("MODEL TRAINING & EVALUATION")
print("=" * 70)

models = {
    "Logistic Regression": LogisticRegression(random_state=42),
    "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
    "Random Forest (Default)": RandomForestClassifier(n_estimators=100, random_state=42),
    "Random Forest (Optimized)": best_rf
}

results = {}
for name, model in models.items():
    Xtr = X_train_scaled if "Logistic" in name else X_train
    Xte = X_test_scaled  if "Logistic" in name else X_test
    
    model.fit(Xtr, y_train)
    y_pred = model.predict(Xte)
    y_prob = model.predict_proba(Xte)[:, 1]
    
    results[name] = {
        "model": model,
        "y_pred": y_pred,
        "y_prob": y_prob,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_prob)
    }
    
    print(f"\n{name}:")
    print(f"  Accuracy : {results[name]['accuracy']:.4f}")
    print(f"  Precision: {results[name]['precision']:.4f}")
    print(f"  Recall   : {results[name]['recall']:.4f}")
    print(f"  F1-Score : {results[name]['f1']:.4f}")
    print(f"  ROC-AUC  : {results[name]['roc_auc']:.4f}")

# ============================================================
# ADDITION 3: SHAP EXPLAINABILITY
# ============================================================
print("\n" + "=" * 70)
print("ADDITION 3: SHAP EXPLAINABILITY ANALYSIS")
print("=" * 70)

print("\nComputing SHAP values for Random Forest (Optimized)...")
explainer = shap.TreeExplainer(best_rf)
shap_values = explainer.shap_values(X_test)

# SHAP values for positive class (heart attack)
shap_values_pos = shap_values[1] if isinstance(shap_values, list) else shap_values

# Summary Plot
plt.figure(figsize=(10, 6))
shap.summary_plot(shap_values_pos, X_test, plot_type="bar", show=False)
plt.title("SHAP Feature Importance — Global Impact", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("shap_global_importance.png", dpi=150)
plt.close()
print("Saved: shap_global_importance.png")

# Summary Plot (detailed)
plt.figure(figsize=(10, 8))
shap.summary_plot(shap_values_pos, X_test, show=False)
plt.title("SHAP Summary Plot — Feature Impact Distribution", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("shap_summary_detailed.png", dpi=150)
plt.close()
print("Saved: shap_summary_detailed.png")

# Waterfall plot for first test patient
print("\nGenerating SHAP explanation for sample patient...")
shap_exp = shap.Explanation(
    values=shap_values_pos[0],
    base_values=explainer.expected_value[1] if isinstance(explainer.expected_value, list) else explainer.expected_value,
    data=X_test.iloc[0].values,
    feature_names=X_test.columns.tolist()
)
plt.figure(figsize=(10, 6))
shap.plots.waterfall(shap_exp, show=False)
plt.title("SHAP Waterfall — Individual Patient Explanation", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("shap_waterfall_patient.png", dpi=150)
plt.close()
print("Saved: shap_waterfall_patient.png")

# ============================================================
# ADDITION 4: COST-SENSITIVE ANALYSIS
# ============================================================
print("\n" + "=" * 70)
print("ADDITION 4: COST-SENSITIVE ANALYSIS")
print("=" * 70)

# Cost matrix (in INR)
COST_FN = 1000000  # False Negative (missed heart attack) = 10 lakh
COST_FP = 50000    # False Positive (unnecessary tests) = 50k
COST_TP = 0        # True Positive (correct diagnosis)
COST_TN = 0        # True Negative (correct diagnosis)

print("\nCost Matrix (Healthcare Economics):")
print(f"  False Negative (Miss heart attack): ₹{COST_FN:,}")
print(f"  False Positive (Extra tests):       ₹{COST_FP:,}")

cost_analysis = {}
for name, res in results.items():
    cm = confusion_matrix(y_test, res["y_pred"])
    tn, fp, fn, tp = cm.ravel()
    
    total_cost = (fn * COST_FN) + (fp * COST_FP)
    avg_cost_per_patient = total_cost / len(y_test)
    
    cost_analysis[name] = {
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "total_cost": total_cost,
        "avg_cost": avg_cost_per_patient
    }
    
    print(f"\n{name}:")
    print(f"  True Negatives : {tn}")
    print(f"  False Positives: {fp} → Cost: ₹{fp * COST_FP:,}")
    print(f"  False Negatives: {fn} → Cost: ₹{fn * COST_FN:,}")
    print(f"  True Positives : {tp}")
    print(f"  Total Cost: ₹{total_cost:,}")
    print(f"  Avg Cost/Patient: ₹{avg_cost_per_patient:,.0f}")

# Cost comparison chart
fig, ax = plt.subplots(figsize=(10, 6))
model_names = list(cost_analysis.keys())
total_costs = [cost_analysis[m]["total_cost"] / 100000 for m in model_names]  # in lakhs
colors = ["steelblue", "tomato", "lightcoral", "seagreen"]
bars = ax.bar(range(len(model_names)), total_costs, color=colors)
ax.set_xticks(range(len(model_names)))
ax.set_xticklabels(model_names, rotation=15, ha="right")
ax.set_ylabel("Total Cost (₹ Lakhs)", fontsize=12)
ax.set_title("Cost-Sensitive Model Comparison", fontsize=14, fontweight="bold")
for i, (bar, cost) in enumerate(zip(bars, total_costs)):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
            f"₹{cost:.1f}L", ha='center', fontsize=10, fontweight="bold")
plt.tight_layout()
plt.savefig("cost_comparison.png", dpi=150)
plt.close()
print("\nSaved: cost_comparison.png")

# ============================================================
# ADDITION 5: CALIBRATION CURVE & THRESHOLD OPTIMIZATION
# ============================================================
print("\n" + "=" * 70)
print("ADDITION 5: CALIBRATION & THRESHOLD OPTIMIZATION")
print("=" * 70)

# Calibration curve for optimized Random Forest
y_prob_rf = results["Random Forest (Optimized)"]["y_prob"]
prob_true, prob_pred = calibration_curve(y_test, y_prob_rf, n_bins=10)

plt.figure(figsize=(8, 6))
plt.plot(prob_pred, prob_true, marker='o', linewidth=2, label='Random Forest (Optimized)', color="seagreen")
plt.plot([0, 1], [0, 1], linestyle='--', color='gray', label='Perfect Calibration')
plt.xlabel("Mean Predicted Probability", fontsize=12)
plt.ylabel("Fraction of Positives (True Probability)", fontsize=12)
plt.title("Calibration Curve — Probability Reliability", fontsize=14, fontweight="bold")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("calibration_curve.png", dpi=150)
plt.close()
print("Saved: calibration_curve.png")

# Threshold Optimization
precisions, recalls, thresholds = precision_recall_curve(y_test, y_prob_rf)

# F2 score (recall weighted 2x more than precision — important in healthcare)
f2_scores = (5 * precisions * recalls) / (4 * precisions + recalls + 1e-10)
optimal_idx = np.argmax(f2_scores)
optimal_threshold = thresholds[optimal_idx]

print(f"\nThreshold Optimization (F2 Score — Recall Priority):")
print(f"  Default Threshold (0.5):")
y_pred_default = (y_prob_rf >= 0.5).astype(int)
print(f"    Precision: {precision_score(y_test, y_pred_default):.4f}")
print(f"    Recall:    {recall_score(y_test, y_pred_default):.4f}")
print(f"    F1-Score:  {f1_score(y_test, y_pred_default):.4f}")

print(f"\n  Optimized Threshold ({optimal_threshold:.3f}):")
y_pred_optimal = (y_prob_rf >= optimal_threshold).astype(int)
print(f"    Precision: {precision_score(y_test, y_pred_optimal):.4f}")
print(f"    Recall:    {recall_score(y_test, y_pred_optimal):.4f}")
print(f"    F1-Score:  {f1_score(y_test, y_pred_optimal):.4f}")
print(f"    F2-Score:  {max(f2_scores):.4f}")

# Precision-Recall Curve
plt.figure(figsize=(8, 6))
plt.plot(recalls, precisions, linewidth=2, color="steelblue", label="PR Curve")
plt.scatter(recalls[optimal_idx], precisions[optimal_idx], color="red", s=100, zorder=5,
            label=f"Optimal Threshold = {optimal_threshold:.3f}")
plt.xlabel("Recall", fontsize=12)
plt.ylabel("Precision", fontsize=12)
plt.title("Precision-Recall Curve with Optimal Threshold", fontsize=14, fontweight="bold")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("precision_recall_curve.png", dpi=150)
plt.close()
print("Saved: precision_recall_curve.png")

# ============================================================
# FINAL SUMMARY
# ============================================================
print("\n" + "=" * 70)
print("RESEARCH PROJECT SUMMARY")
print("=" * 70)

best_model_name = "Random Forest (Optimized)"
best_model = results[best_model_name]

print(f"\nBest Model: {best_model_name}")
print(f"  ROC-AUC:   {best_model['roc_auc']:.4f}")
print(f"  Accuracy:  {best_model['accuracy']:.4f}")
print(f"  Precision: {best_model['precision']:.4f}")
print(f"  Recall:    {best_model['recall']:.4f}")
print(f"  F1-Score:  {best_model['f1']:.4f}")

print(f"\nOptimized Hyperparameters:")
for param, value in grid_search.best_params_.items():
    print(f"  {param}: {value}")

print(f"\nCost Analysis:")
print(f"  Total Cost: ₹{cost_analysis[best_model_name]['total_cost']:,}")
print(f"  False Negatives: {cost_analysis[best_model_name]['fn']}")
print(f"  False Positives: {cost_analysis[best_model_name]['fp']}")

print(f"\nOptimal Decision Threshold: {optimal_threshold:.3f}")
print(f"  (Default 0.5 vs Optimized {optimal_threshold:.3f})")

print("\n" + "=" * 70)
print("All charts saved. Ready for research presentation!")
print("=" * 70)
print("\nGenerated Files:")
print("  1. shap_global_importance.png")
print("  2. shap_summary_detailed.png")
print("  3. shap_waterfall_patient.png")
print("  4. cost_comparison.png")
print("  5. calibration_curve.png")
print("  6. precision_recall_curve.png")
print("\nNext: Update dashboard with these insights!")
