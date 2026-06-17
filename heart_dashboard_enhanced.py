# ============================================================
# Heart Attack Risk — Enhanced Research Dashboard
# FINAL VERSION - SHAP Fixed for numpy.ndarray output
# Run: streamlit run heart_dashboard_enhanced.py
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import shap
from datetime import datetime
from io import BytesIO

from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, roc_curve, confusion_matrix,
    precision_recall_curve
)

try:
    from sklearn.metrics import calibration_curve

    HAS_CALIBRATION = True
except ImportError:
    HAS_CALIBRATION = False

from scipy import stats
import warnings

warnings.filterwarnings("ignore")

# ============================================================
st.set_page_config(
    page_title="Heart Attack Research Dashboard",
    page_icon="❤️", layout="wide",
    initial_sidebar_state="expanded"
)

st.title("❤️ Heart Attack Risk Prediction — Research Dashboard")
st.markdown("**MSc Research Project | Enhanced ML Pipeline with Advanced Analytics**")
st.markdown("---")


def extract_shap_values(shap_output, sample_index=0):
    """
    FIXED: Extract SHAP values correctly for both list and ndarray outputs.
    TYPE: numpy.ndarray - IS LIST: False (confirmed on this system)
    Shape is typically (n_samples, n_features, n_classes) or (n_samples, n_features)
    """
    arr = np.array(shap_output)

    if arr.ndim == 3:
        # Shape: (n_samples, n_features, n_classes) - take positive class
        return [float(arr[sample_index, i, 1]) for i in range(arr.shape[1])]
    elif arr.ndim == 2:
        # Shape: (n_samples, n_features)
        return [float(arr[sample_index, i]) for i in range(arr.shape[1])]
    elif arr.ndim == 1:
        # Shape: (n_features,)
        return [float(arr[i]) for i in range(arr.shape[0])]
    else:
        return [0.0] * 13


@st.cache_data
def load_data():
    df = pd.read_csv("heart.csv")
    df.columns = [
        "age", "sex", "chest_pain", "resting_bp", "cholesterol",
        "fasting_bs", "rest_ecg", "max_hr", "exercise_angina",
        "st_depression", "st_slope", "num_vessels", "thal", "target"
    ]
    df["target"] = (df["target"] > 0).astype(int)
    df.fillna(df.median(), inplace=True)
    return df


@st.cache_data
def train_models_enhanced(df):
    X = df.drop("target", axis=1)
    y = df["target"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    cv_results = {}
    models_cv = {
        "Logistic Regression": LogisticRegression(random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
    }
    for name, model in models_cv.items():
        Xtr = X_train_s if name == "Logistic Regression" else X_train
        scores = cross_val_score(model, Xtr, y_train, cv=5, scoring='roc_auc')
        cv_results[name] = scores

    param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [5, 10, None],
        'min_samples_split': [2, 5]
    }
    grid_search = GridSearchCV(
        RandomForestClassifier(random_state=42),
        param_grid, cv=5, scoring='roc_auc', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    best_rf = grid_search.best_estimator_

    models = {
        "Logistic Regression": LogisticRegression(random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
        "Random Forest (Default)": RandomForestClassifier(n_estimators=100, random_state=42),
        "Random Forest (Optimized)": best_rf
    }
    results = {}
    for name, model in models.items():
        Xtr = X_train_s if "Logistic" in name else X_train
        Xte = X_test_s if "Logistic" in name else X_test
        model.fit(Xtr, y_train)
        y_pred = model.predict(Xte)
        y_prob = model.predict_proba(Xte)[:, 1]
        results[name] = {
            "model": model, "y_pred": y_pred, "y_prob": y_prob,
            "accuracy": round(accuracy_score(y_test, y_pred), 4),
            "precision": round(precision_score(y_test, y_pred), 4),
            "recall": round(recall_score(y_test, y_pred), 4),
            "f1": round(f1_score(y_test, y_pred), 4),
            "roc_auc": round(roc_auc_score(y_test, y_prob), 4),
        }

    explainer = shap.TreeExplainer(best_rf)
    shap_raw = explainer.shap_values(X_test)
    shap_arr = np.array(shap_raw)
    if shap_arr.ndim == 3:
        shap_values_pos = shap_arr[:, :, 1]
    else:
        shap_values_pos = shap_arr

    COST_FN = 1000000
    COST_FP = 50000
    cost_analysis = {}
    for name, res in results.items():
        cm = confusion_matrix(y_test, res["y_pred"])
        tn, fp, fn, tp = cm.ravel()
        cost_analysis[name] = {
            "tn": tn, "fp": fp, "fn": fn, "tp": tp,
            "total_cost": (fn * COST_FN) + (fp * COST_FP)
        }

    y_prob_best = results["Random Forest (Optimized)"]["y_prob"]
    precisions, recalls, thresholds = precision_recall_curve(y_test, y_prob_best)
    f2_scores = (5 * precisions * recalls) / (4 * precisions + recalls + 1e-10)
    optimal_threshold = round(thresholds[np.argmax(f2_scores)], 3)

    if HAS_CALIBRATION:
        prob_true, prob_pred = calibration_curve(y_test, y_prob_best, n_bins=10)
    else:
        prob_true, prob_pred = np.array([]), np.array([])

    return (results, X_train, X_test, y_test, X.columns.tolist(), scaler,
            cv_results, grid_search, shap_values_pos, cost_analysis,
            optimal_threshold, precisions, recalls, thresholds, prob_true, prob_pred)


# ============================================================
# PDF Report - WITH PATIENT-SPECIFIC XAI
# ============================================================
def generate_pdf_report(patient_data, prediction_results, model_name,
                        patient_shap_values=None, feature_names_list=None):
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter,
                            topMargin=0.75 * inch, bottomMargin=0.75 * inch,
                            leftMargin=0.75 * inch, rightMargin=0.75 * inch)
    story = []
    styles = getSampleStyleSheet()

    title_style = ParagraphStyle('T', parent=styles['Heading1'], fontSize=24,
                                 textColor=colors.HexColor('#1F3864'), spaceAfter=12,
                                 alignment=TA_CENTER, fontName='Helvetica-Bold')
    heading_style = ParagraphStyle('H', parent=styles['Heading2'], fontSize=14,
                                   textColor=colors.HexColor('#2E75B6'), spaceAfter=10, spaceBefore=15,
                                   fontName='Helvetica-Bold')
    normal_style = ParagraphStyle('N', parent=styles['Normal'],
                                  fontSize=11, leading=14, fontName='Helvetica')

    story.append(Paragraph("HEART ATTACK RISK ASSESSMENT REPORT", title_style))
    story.append(Spacer(1, 0.2 * inch))
    story.append(Paragraph(f"<b>Generated:</b> {datetime.now().strftime('%B %d, %Y at %I:%M %p')}", normal_style))
    story.append(Paragraph(f"<b>Model:</b> {model_name}", normal_style))
    story.append(Spacer(1, 0.3 * inch))

    prob = prediction_results['probability']
    risk_level = prediction_results['risk_level']
    risk_color = colors.HexColor(
        '#E24B4A' if risk_level == "HIGH" else '#EF9F27' if risk_level == "MEDIUM" else '#1D9E75')

    result_table = Table(
        [['PREDICTION RESULT'], [prediction_results['prediction']],
         [f'Risk Level: {risk_level}'], [f'Probability: {prob}%']],
        colWidths=[6.5 * inch]
    )
    result_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#1F3864')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'), ('FONTSIZE', (0, 0), (-1, 0), 12),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
        ('BACKGROUND', (0, 1), (-1, 1), risk_color),
        ('TEXTCOLOR', (0, 1), (-1, 1), colors.white),
        ('FONTNAME', (0, 1), (-1, 1), 'Helvetica-Bold'), ('FONTSIZE', (0, 1), (-1, 1), 18),
        ('TOPPADDING', (0, 1), (-1, 1), 15), ('BOTTOMPADDING', (0, 1), (-1, 1), 15),
        ('GRID', (0, 0), (-1, -1), 1, colors.grey),
        ('FONTNAME', (0, 2), (-1, -1), 'Helvetica'), ('FONTSIZE', (0, 2), (-1, -1), 11),
        ('TOPPADDING', (0, 2), (-1, -1), 8), ('BOTTOMPADDING', (0, 2), (-1, -1), 8),
    ]))
    story.append(result_table)
    story.append(Spacer(1, 0.3 * inch))

    # ===== XAI SECTION IN PDF =====
    if (patient_shap_values is not None and feature_names_list is not None
            and len(patient_shap_values) == len(feature_names_list)):

        story.append(Paragraph("WHY THIS PREDICTION? (Explainable AI)", heading_style))
        story.append(Paragraph(
            "Top risk factors for THIS patient — identified by SHAP AI analysis:",
            normal_style))
        story.append(Spacer(1, 0.15 * inch))

        factor_list = sorted(
            [(feature_names_list[i], float(patient_shap_values[i]))
             for i in range(len(feature_names_list))],
            key=lambda x: abs(x[1]), reverse=True
        )
        top_risk = [f for f in factor_list if f[1] > 0][:3]
        top_safe = [f for f in factor_list if f[1] < 0][:2]

        pvm = {
            'age': f"{patient_data.get('age', 'N/A')} years",
            'sex': patient_data.get('sex_label', 'N/A'),
            'chest_pain': patient_data.get('chest_pain_label', 'N/A'),
            'resting_bp': f"{patient_data.get('resting_bp', 'N/A')} mm Hg",
            'cholesterol': f"{patient_data.get('cholesterol', 'N/A')} mg/dl",
            'fasting_bs': patient_data.get('fasting_bs_label', 'N/A'),
            'rest_ecg': patient_data.get('rest_ecg_label', 'N/A'),
            'max_hr': f"{patient_data.get('max_hr', 'N/A')} bpm",
            'exercise_angina': patient_data.get('exercise_angina_label', 'N/A'),
            'st_depression': f"{patient_data.get('st_depression', 'N/A')} mm",
            'st_slope': patient_data.get('st_slope_label', 'N/A'),
            'num_vessels': f"{patient_data.get('num_vessels', 'N/A')} vessels",
            'thal': patient_data.get('thal_label', 'N/A')
        }

        em = {
            'cholesterol': "High cholesterol forms plaques in arteries",
            'max_hr': "Low max HR = poor cardiac reserve",
            'chest_pain': "Chest pain type indicates cardiac stress",
            'st_depression': "ECG shows oxygen starvation of heart",
            'age': "Age-related arterial stiffening increases risk",
            'resting_bp': "Elevated BP damages artery walls",
            'num_vessels': "Blocked coronary vessels reduce blood flow",
            'st_slope': "Abnormal ST slope indicates ischemia",
            'exercise_angina': "Exercise chest pain = inadequate blood supply",
            'thal': "Thalassemia defect = blood flow abnormality",
            'sex': "Male sex = higher CVD risk at younger ages",
            'fasting_bs': "High blood sugar suggests diabetes",
            'rest_ecg': "Resting ECG abnormality = heart stress"
        }

        rows = [['Risk Factor', 'Your Value', 'Impact', 'Why It Matters']]
        for fname, val in top_risk:
            rows.append([
                fname.replace('_', ' ').title(),
                pvm.get(fname, 'N/A'),
                f"+{abs(val) * 100:.1f}%",
                em.get(fname, 'Contributes to elevated risk')
            ])
        for fname, val in top_safe:
            rows.append([
                fname.replace('_', ' ').title() + " (Protective)",
                pvm.get(fname, 'N/A'),
                f"-{abs(val) * 100:.1f}%",
                "Helps reduce overall heart attack risk"
            ])

        xai_table = Table(rows, colWidths=[1.5 * inch, 1.2 * inch, 0.8 * inch, 3.0 * inch])
        xai_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#2E75B6')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 9),
            ('ALIGN', (0, 0), (-1, 0), 'CENTER'),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
            ('FONTNAME', (0, 1), (-1, -1), 'Helvetica'),
            ('FONTSIZE', (0, 1), (-1, -1), 8),
            ('TOPPADDING', (0, 0), (-1, -1), 5),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
            ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ]))
        story.append(xai_table)
        story.append(Spacer(1, 0.1 * inch))
        story.append(Paragraph(
            "<b>How to Read:</b> (+) INCREASES risk, (-) DECREASES risk. "
            "AI analyzed all 13 clinical features for this specific patient.",
            normal_style))
        story.append(Spacer(1, 0.3 * inch))
    # ===== END XAI =====

    # Patient Info
    story.append(Paragraph("PATIENT INFORMATION", heading_style))
    pt = Table([
        ['Parameter', 'Value', 'Parameter', 'Value'],
        ['Age', f"{patient_data['age']} years", 'Sex', patient_data['sex_label']],
        ['Resting BP', f"{patient_data['resting_bp']} mm Hg", 'Max HR', f"{patient_data['max_hr']} bpm"],
        ['Cholesterol', f"{patient_data['cholesterol']} mg/dl", 'Fasting BS', patient_data['fasting_bs_label']],
        ['Chest Pain', patient_data['chest_pain_label'], 'Exercise Angina', patient_data['exercise_angina_label']],
        ['Resting ECG', patient_data['rest_ecg_label'], 'ST Depression', f"{patient_data['st_depression']}"],
        ['ST Slope', patient_data['st_slope_label'], 'Major Vessels', f"{patient_data['num_vessels']}"],
        ['Thalassemia', patient_data['thal_label'], '', '']
    ], colWidths=[1.8 * inch, 1.45 * inch, 1.8 * inch, 1.45 * inch])
    pt.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#2E75B6')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'), ('FONTSIZE', (0, 0), (-1, 0), 10),
        ('BACKGROUND', (0, 1), (0, -1), colors.HexColor('#EBF3FB')),
        ('BACKGROUND', (2, 1), (2, -1), colors.HexColor('#EBF3FB')),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
        ('FONTNAME', (0, 1), (-1, -1), 'Helvetica'), ('FONTSIZE', (0, 1), (-1, -1), 10),
        ('TOPPADDING', (0, 0), (-1, -1), 6), ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
    ]))
    story.append(pt)
    story.append(Spacer(1, 0.3 * inch))

    story.append(Paragraph("CLINICAL INTERPRETATION", heading_style))
    interp = {
        "HIGH": "<b>High Risk:</b> Significant heart attack indicators. Immediate cardiologist consultation strongly recommended.",
        "MEDIUM": "<b>Moderate Risk:</b> Concerning cardiovascular risk factors. Comprehensive cardiac evaluation recommended.",
        "LOW": "<b>Low Risk:</b> Lower probability of immediate risk. Regular health checkups remain important."
    }
    story.append(Paragraph(interp[risk_level], normal_style))
    story.append(Spacer(1, 0.2 * inch))

    story.append(Paragraph("RECOMMENDATIONS", heading_style))
    for i, rec in enumerate([
        "Consult a qualified cardiologist for professional medical evaluation",
        "Undergo diagnostic tests (ECG, stress test, angiography as advised)",
        "Monitor blood pressure and cholesterol levels regularly",
        "Adopt heart-healthy lifestyle: balanced diet, exercise, stress management"
    ], 1):
        story.append(Paragraph(f"{i}. {rec}", normal_style))
        story.append(Spacer(1, 0.08 * inch))

    story.append(Spacer(1, 0.3 * inch))
    story.append(Paragraph("DISCLAIMER", heading_style))
    story.append(Paragraph(
        "<b>Research purposes only.</b> NOT a substitute for professional diagnosis. "
        "Always consult a licensed cardiologist.", normal_style))

    doc.build(story)
    buffer.seek(0)
    return buffer


# ============================================================
try:
    df = load_data()
except FileNotFoundError:
    st.error("❌ 'heart.csv' not found.")
    st.stop()

(results, X_train, X_test, y_test, feature_names, scaler,
 cv_results, grid_search, shap_values, cost_analysis,
 optimal_threshold, precisions, recalls, thresholds, prob_true, prob_pred) = train_models_enhanced(df)

# Sidebar
st.sidebar.title("📊 Navigation")
page = st.sidebar.radio("Select Page", [
    "🏠 Overview", "📈 EDA", "🤖 Model Performance",
    "🔬 Research Analysis", "❤️ Risk Predictor"
])
st.sidebar.markdown("---")
st.sidebar.markdown("### 📚 Research Features")
st.sidebar.markdown("""
- ✅ 5-Fold Cross-Validation
- ✅ Hyperparameter Tuning
- ✅ SHAP Explainability
- ✅ Cost-Sensitive Analysis
- ✅ Calibration & Threshold Optimization
- ✅ Patient-Specific XAI
""")
st.sidebar.markdown("**MSc Final Year Project**")

# PAGE 1: Overview
if page == "🏠 Overview":
    st.header("🏠 Dataset Overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Patients", df.shape[0])
    c2.metric("Features", df.shape[1] - 1)
    c3.metric("Heart Attack Cases", int(df["target"].sum()))
    c4.metric("No Heart Attack", int((df["target"] == 0).sum()))
    st.subheader("📋 Sample Data")
    st.dataframe(df.head(10), use_container_width=True)
    st.subheader("📊 Statistical Summary")
    st.dataframe(df.describe().round(2), use_container_width=True)
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Outcome Distribution")
        counts = df["target"].value_counts().reset_index()
        counts.columns = ["Target", "Count"]
        counts["Label"] = counts["Target"].map({0: "No Heart Attack", 1: "Heart Attack"})
        fig = px.pie(counts, values="Count", names="Label",
                     color_discrete_sequence=["steelblue", "tomato"])
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        st.subheader("Age Distribution")
        fig2 = px.histogram(df, x="age",
                            color=df["target"].map({0: "No Heart Attack", 1: "Heart Attack"}),
                            barmode="group", opacity=0.9,
                            color_discrete_map={"No Heart Attack": "steelblue", "Heart Attack": "tomato"},
                            labels={"color": "Outcome"})
        st.plotly_chart(fig2, use_container_width=True)

# PAGE 2: EDA
elif page == "📈 EDA":
    st.header("📈 Exploratory Data Analysis")
    feature = st.selectbox("Select Feature", feature_names)
    fig = px.histogram(df, x=feature,
                       color=df["target"].map({0: "No Heart Attack", 1: "Heart Attack"}),
                       barmode="group", opacity=0.9,
                       color_discrete_map={"No Heart Attack": "steelblue", "Heart Attack": "tomato"},
                       labels={"color": "Outcome"})
    st.plotly_chart(fig, use_container_width=True)
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Correlation Heatmap")
        fig2 = px.imshow(df.corr().round(2), text_auto=True,
                         color_continuous_scale="RdBu_r", aspect="auto")
        st.plotly_chart(fig2, use_container_width=True)
    with col2:
        st.subheader("Age vs Max Heart Rate")
        fig3 = px.scatter(df, x="age", y="max_hr",
                          color=df["target"].map({0: "No Heart Attack", 1: "Heart Attack"}),
                          color_discrete_map={"No Heart Attack": "steelblue", "Heart Attack": "tomato"},
                          labels={"color": "Outcome"}, opacity=0.7)
        st.plotly_chart(fig3, use_container_width=True)

# PAGE 3: Model Performance
elif page == "🤖 Model Performance":
    st.header("🤖 Model Performance Comparison")
    metrics_df = pd.DataFrame({
        name: {"Accuracy": res["accuracy"], "Precision": res["precision"],
               "Recall": res["recall"], "F1-Score": res["f1"], "ROC-AUC": res["roc_auc"]}
        for name, res in results.items()
    }).T.reset_index().rename(columns={"index": "Model"})
    st.subheader("📊 Metrics Summary")
    st.dataframe(metrics_df, use_container_width=True)
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Metrics Bar Chart")
        melted = metrics_df.melt(id_vars="Model", var_name="Metric", value_name="Score")
        fig = px.bar(melted, x="Metric", y="Score", color="Model", barmode="group",
                     color_discrete_sequence=["steelblue", "tomato", "lightcoral", "seagreen"])
        fig.update_yaxes(range=[0, 1])
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        st.subheader("ROC Curves")
        fig2 = go.Figure()
        for (name, res), c in zip(results.items(), ["steelblue", "tomato", "lightcoral", "seagreen"]):
            fpr, tpr, _ = roc_curve(y_test, res["y_prob"])
            fig2.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines",
                                      name=f"{name} ({res['roc_auc']})", line=dict(color=c, width=2)))
        fig2.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines",
                                  name="Random", line=dict(dash="dash", color="gray")))
        fig2.update_layout(xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
        st.plotly_chart(fig2, use_container_width=True)
    st.subheader("Confusion Matrix")
    model_choice = st.selectbox("Select Model", list(results.keys()))
    cm = confusion_matrix(y_test, results[model_choice]["y_pred"])
    fig3 = px.imshow(cm, text_auto=True, color_continuous_scale="Reds",
                     x=["No Heart Attack", "Heart Attack"], y=["No Heart Attack", "Heart Attack"],
                     labels=dict(x="Predicted", y="Actual"))
    st.plotly_chart(fig3, use_container_width=True)

# PAGE 4: Research Analysis
elif page == "🔬 Research Analysis":
    st.header("🔬 Advanced Research Analytics")

    st.subheader("1️⃣ Cross-Validation Analysis")
    cv_df = pd.DataFrame({
        "Model": list(cv_results.keys()),
        "Mean ROC-AUC": [round(s.mean(), 4) for s in cv_results.values()],
        "Std Dev": [round(s.std(), 4) for s in cv_results.values()]
    })
    st.dataframe(cv_df, use_container_width=True)
    t_stat, p_val = stats.ttest_ind(cv_results["Random Forest"], cv_results["Logistic Regression"])
    if p_val < 0.05:
        st.success(f"✅ Random Forest is statistically significantly better (p={p_val:.4f})")

    st.markdown("---")
    st.subheader("2️⃣ Hyperparameter Optimization")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Best Parameters:**")
        for p, v in grid_search.best_params_.items():
            st.write(f"- **{p}:** {v}")
    with col2:
        st.metric("Best CV ROC-AUC", f"{grid_search.best_score_:.4f}")
        st.metric("Improvement",
                  f"+{(results['Random Forest (Optimized)']['roc_auc'] - results['Random Forest (Default)']['roc_auc']) * 100:.1f}%")

    st.markdown("---")
    st.subheader("3️⃣ SHAP Explainability")
    shap_data = [{"Feature": str(f), "Importance": round(float(np.mean(np.abs(shap_values[:, i]))), 4)}
                 for i, f in enumerate(feature_names)]
    shap_df = pd.DataFrame(shap_data).sort_values("Importance", ascending=False)
    st.dataframe(shap_df, use_container_width=True)
    st.info("💡 Higher SHAP = more important. Chest pain and max heart rate are strongest predictors.")

    st.markdown("---")
    st.subheader("4️⃣ Cost-Sensitive Analysis")
    cost_df = pd.DataFrame({
        "Model": list(cost_analysis.keys()),
        "False Negatives": [cost_analysis[m]["fn"] for m in cost_analysis],
        "False Positives": [cost_analysis[m]["fp"] for m in cost_analysis],
        "Total Cost (₹)": [f"₹{cost_analysis[m]['total_cost']:,}" for m in cost_analysis]
    })
    st.dataframe(cost_df, use_container_width=True)
    cost_lakhs = [cost_analysis[m]["total_cost"] / 100000 for m in cost_analysis]
    fig_cost = go.Figure(data=[go.Bar(x=list(cost_analysis.keys()), y=cost_lakhs,
                                      marker_color=["steelblue", "tomato", "lightcoral", "seagreen"])])
    fig_cost.update_layout(title="Cost Comparison (₹ Lakhs)")
    st.plotly_chart(fig_cost, use_container_width=True)
    best_m = min(cost_analysis, key=lambda m: cost_analysis[m]["total_cost"])
    st.success(f"🏆 Best: {best_m} — ₹{cost_analysis[best_m]['total_cost']:,}")

    st.markdown("---")
    st.subheader("5️⃣ Calibration & Threshold Optimization")
    col1, col2 = st.columns(2)
    with col1:
        if HAS_CALIBRATION and len(prob_true) > 0:
            fig_cal = go.Figure()
            fig_cal.add_trace(go.Scatter(x=prob_pred, y=prob_true, mode="lines+markers",
                                         name="RF Optimized", line=dict(color="seagreen", width=2)))
            fig_cal.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines",
                                         name="Perfect", line=dict(dash="dash", color="gray")))
            st.plotly_chart(fig_cal, use_container_width=True)
        else:
            st.warning("⚠️ pip install --upgrade scikit-learn")
    with col2:
        fig_pr = go.Figure()
        fig_pr.add_trace(go.Scatter(x=recalls, y=precisions, mode="lines", line=dict(color="steelblue")))
        f2s = (5 * precisions * recalls) / (4 * precisions + recalls + 1e-10)
        oi = np.argmax(f2s)
        fig_pr.add_trace(go.Scatter(x=[recalls[oi]], y=[precisions[oi]], mode="markers",
                                    marker=dict(size=15, color="red"), name=f"Optimal ({optimal_threshold})"))
        fig_pr.update_layout(xaxis_title="Recall", yaxis_title="Precision")
        st.plotly_chart(fig_pr, use_container_width=True)
    st.markdown(f"**Optimal Threshold: {optimal_threshold}** — Maximizes recall to catch more heart attacks")

# PAGE 5: Risk Predictor WITH PATIENT-SPECIFIC XAI
elif page == "❤️ Risk Predictor":
    st.header("❤️ Heart Attack Risk Predictor")
    st.markdown("**With Patient-Specific Explainable AI (SHAP)**")

    col1, col2 = st.columns(2)
    with col1:
        age = st.slider("Age (years)", 20, 80, 45)
        sex = st.radio("Sex", [1, 0], format_func=lambda x: "Male" if x == 1 else "Female")
        chest_pain = st.selectbox("Chest Pain Type", [0, 1, 2, 3],
                                  format_func=lambda x: {0: "Typical Angina", 1: "Atypical Angina",
                                                         2: "Non-Anginal Pain", 3: "Asymptomatic"}[x])
        resting_bp = st.slider("Resting BP (mm Hg)", 80, 200, 130)
        cholesterol = st.slider("Cholesterol (mg/dl)", 100, 400, 240)
        fasting_bs = st.radio("Fasting Blood Sugar > 120", [0, 1],
                              format_func=lambda x: "Yes" if x == 1 else "No")
    with col2:
        rest_ecg = st.selectbox("Resting ECG", [0, 1, 2],
                                format_func=lambda x: {0: "Normal", 1: "ST-T Abnormality", 2: "LV Hypertrophy"}[x])
        max_hr = st.slider("Max Heart Rate", 60, 220, 150)
        exercise_angina = st.radio("Exercise Angina", [0, 1],
                                   format_func=lambda x: "Yes" if x == 1 else "No")
        st_depression = st.slider("ST Depression", 0.0, 6.0, 1.0, step=0.1)
        st_slope = st.selectbox("ST Slope", [0, 1, 2],
                                format_func=lambda x: {0: "Upsloping", 1: "Flat", 2: "Downsloping"}[x])
        num_vessels = st.slider("Major Vessels", 0, 3, 0)
        thal = st.selectbox("Thalassemia", [1, 2, 3],
                            format_func=lambda x: {1: "Normal", 2: "Fixed Defect", 3: "Reversible Defect"}[x])

    model_sel = st.selectbox("Prediction Model", list(results.keys()), index=3)
    use_opt = st.checkbox("Use Optimized Threshold (0.38)", value=True)
    threshold = optimal_threshold if use_opt else 0.5

    if st.button("🔍 Predict Heart Attack Risk", type="primary"):
        input_arr = np.array([[age, sex, chest_pain, resting_bp, cholesterol,
                               fasting_bs, rest_ecg, max_hr, exercise_angina,
                               st_depression, st_slope, num_vessels, thal]])
        model = results[model_sel]["model"]
        if "Logistic" in model_sel:
            prob = model.predict_proba(scaler.transform(input_arr))[0][1]
        else:
            prob = model.predict_proba(input_arr)[0][1]

        pred = 1 if prob >= threshold else 0
        pct = round(prob * 100, 1)

        st.markdown("---")
        if pct >= 70:
            st.error(f"⚠️ **HIGH RISK** — {pct}%")
        elif pct >= 40:
            st.warning(f"🟡 **MEDIUM RISK** — {pct}%")
        else:
            st.success(f"✅ **LOW RISK** — {pct}%")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Probability", f"{pct}%")
        m2.metric("Prediction", "Heart Attack" if pred == 1 else "No Heart Attack")
        m3.metric("Risk Level", "HIGH" if pct >= 70 else "MEDIUM" if pct >= 40 else "LOW")
        m4.metric("Model", model_sel.split("(")[0].strip())

        gauge_color = "tomato" if pct >= 70 else "#EF9F27" if pct >= 40 else "steelblue"
        fig = go.Figure(go.Indicator(
            mode="gauge+number+delta", value=pct,
            title={"text": "Heart Attack Risk (%)"},
            delta={"reference": 50, "increasing": {"color": "tomato"}, "decreasing": {"color": "seagreen"}},
            gauge={
                "axis": {"range": [0, 100]}, "bar": {"color": gauge_color},
                "steps": [{"range": [0, 40], "color": "#e1f5ee"},
                          {"range": [40, 70], "color": "#faeeda"},
                          {"range": [70, 100], "color": "#fcebeb"}],
                "threshold": {"line": {"color": "red", "width": 3}, "value": 70}
            }
        ))
        st.plotly_chart(fig, use_container_width=True)

        # ===== PATIENT-SPECIFIC XAI =====
        patient_shap_for_pdf = None

        if "Random Forest" in model_sel:
            st.markdown("---")
            st.subheader("🧠 Why This Prediction? (Explainable AI)")
            st.markdown("**Top risk factors specific to THIS patient:**")

            try:
                explainer_xai = shap.TreeExplainer(model)
                shap_out = explainer_xai.shap_values(input_arr)

                # FIXED: Handle numpy.ndarray (not list) - confirmed on this system
                pat_shap = extract_shap_values(shap_out, sample_index=0)
                patient_shap_for_pdf = pat_shap  # Save for PDF

                factor_list = sorted(
                    [(feature_names[i], pat_shap[i]) for i in range(len(feature_names))],
                    key=lambda x: abs(x[1]), reverse=True
                )
                top_risk = [f for f in factor_list if f[1] > 0][:3]
                top_safe = [f for f in factor_list if f[1] < 0][:2]

                vm = {
                    'age': f"{age} years", 'sex': "Male" if sex == 1 else "Female",
                    'chest_pain': {0: "Typical Angina", 1: "Atypical Angina", 2: "Non-Anginal", 3: "Asymptomatic"}[
                        chest_pain],
                    'resting_bp': f"{resting_bp} mm Hg", 'cholesterol': f"{cholesterol} mg/dl",
                    'fasting_bs': "Yes" if fasting_bs == 1 else "No",
                    'rest_ecg': {0: "Normal", 1: "ST-T Abnormal", 2: "LV Hypertrophy"}[rest_ecg],
                    'max_hr': f"{max_hr} bpm", 'exercise_angina': "Yes" if exercise_angina == 1 else "No",
                    'st_depression': f"{st_depression} mm",
                    'st_slope': {0: "Upsloping", 1: "Flat", 2: "Downsloping"}[st_slope],
                    'num_vessels': f"{num_vessels} vessels",
                    'thal': {1: "Normal", 2: "Fixed Defect", 3: "Reversible Defect"}[thal]
                }

                em = {
                    'cholesterol': f"Cholesterol {cholesterol} mg/dl — {'elevated, increases plaque' if cholesterol > 200 else 'within range'}",
                    'max_hr': f"Max HR {max_hr} bpm — low for age {age} (expected ~{220 - age} bpm), poor cardiac reserve",
                    'chest_pain': {0: "Typical angina — classic cardiac pain during exertion",
                                   1: "Atypical angina — concerning pattern", 2: "Non-anginal pain",
                                   3: "ASYMPTOMATIC — Silent ischemia, most dangerous type"}[chest_pain],
                    'st_depression': f"ST depression {st_depression} mm — oxygen starvation of heart muscle on ECG",
                    'age': f"Age {age} — risk increases with arterial stiffening",
                    'resting_bp': f"BP {resting_bp} mm Hg — {'elevated, damages arteries' if resting_bp > 130 else 'normal range'}",
                    'num_vessels': f"{num_vessels} blocked vessel(s) on fluoroscopy",
                    'st_slope':
                        {0: "Upsloping — normal", 1: "Flat — suggests ischemia", 2: "Downsloping — severe ischemia"}[
                            st_slope],
                    'exercise_angina': "Chest pain during exercise — inadequate blood supply",
                    'thal': {1: "Normal", 2: "Fixed defect — old heart attack scar",
                             3: "Reversible defect — active ischemia"}[thal],
                    'sex': "Male — higher CVD risk at younger ages",
                    'fasting_bs': "High blood sugar — diabetes risk factor" if fasting_bs == 1 else "Normal blood sugar",
                    'rest_ecg': {0: "Normal ECG", 1: "ST-T abnormality", 2: "LV Hypertrophy — thickened heart wall"}[
                        rest_ecg]
                }

                if top_risk:
                    st.markdown("#### ⚠️ PRIMARY RISK FACTORS:")
                    for i, (fname, val) in enumerate(top_risk, 1):
                        impact = abs(val) * 100
                        st.markdown(
                            f"**{i}. {fname.replace('_', ' ').title()}: {vm.get(fname, 'N/A')}** → **+{impact:.1f}% risk**")
                        st.caption(f"   📌 {em.get(fname, 'Contributes to elevated risk')}")
                        st.markdown("")

                if top_safe:
                    st.markdown("#### ✅ PROTECTIVE FACTORS:")
                    for fname, val in top_safe:
                        st.markdown(
                            f"**{fname.replace('_', ' ').title()}: {vm.get(fname, 'N/A')}** → **-{abs(val) * 100:.1f}% risk** ✓")

                st.info("💡 (+) = INCREASES risk | (-) = DECREASES risk | Model analyzed all 13 features for YOU")

            except Exception as e:
                st.warning(f"⚠️ XAI Error: {str(e)}")
                patient_shap_for_pdf = None
        # ===== END XAI =====

        # PDF Download
        st.markdown("---")
        st.subheader("📄 Download Medical Report")

        patient_data_dict = {
            'age': age, 'sex_label': "Male" if sex == 1 else "Female",
            'chest_pain_label': {0: "Typical Angina", 1: "Atypical Angina", 2: "Non-Anginal Pain", 3: "Asymptomatic"}[
                chest_pain],
            'resting_bp': resting_bp, 'cholesterol': cholesterol,
            'fasting_bs_label': "Yes (>120 mg/dl)" if fasting_bs == 1 else "No (≤120 mg/dl)",
            'rest_ecg_label': {0: "Normal", 1: "ST-T Abnormality", 2: "LV Hypertrophy"}[rest_ecg],
            'max_hr': max_hr, 'exercise_angina_label': "Yes" if exercise_angina == 1 else "No",
            'st_depression': st_depression,
            'st_slope_label': {0: "Upsloping", 1: "Flat", 2: "Downsloping"}[st_slope],
            'num_vessels': num_vessels,
            'thal_label': {1: "Normal", 2: "Fixed Defect", 3: "Reversible Defect"}[thal]
        }
        prediction_results_dict = {
            'probability': pct,
            'risk_level': "HIGH" if pct >= 70 else "MEDIUM" if pct >= 40 else "LOW",
            'prediction': "Heart Attack Risk Detected" if pred == 1 else "No Immediate Heart Attack Risk"
        }

        pdf_buffer = generate_pdf_report(
            patient_data_dict, prediction_results_dict, model_sel,
            patient_shap_values=patient_shap_for_pdf,
            feature_names_list=feature_names
        )

        st.download_button(
            label="📥 Download PDF Report",
            data=pdf_buffer,
            file_name=f"Heart_Risk_Report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
            mime="application/pdf", type="primary"
        )
        st.info("💡 Share this report with your cardiologist.")
        st.caption("⚠️ Research purposes only. Consult a qualified cardiologist.")