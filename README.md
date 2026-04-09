# XAI JIT Defect Predictor — Streamlit App

An interactive Streamlit application for **Just-In-Time (JIT) defect prediction** powered by machine learning and explainable AI (XAI).
The app predicts whether a code commit is likely to introduce defects and provides clear, interpretable insights into the prediction.

---

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the Application

```bash
streamlit run app.py
```

---

## ⚙️ What This App Does

* Predicts defect risk for code commits using trained ML models
* Uses **optimized feature engineering** tailored for commit-level data
* Applies **cross-validation (CV) techniques** to ensure robust and reliable model performance
* Provides **SHAP-based explainability** to interpret model decisions

---

## 🔍 Explainability (XAI)

The app integrates **SHAP (SHapley Additive exPlanations)** to make predictions transparent:

* **Local explanations**: Understand why a specific commit is flagged as risky
* **Global insights**: Identify which features most influence predictions overall
* Helps developers **trust and act on model outputs** rather than treating them as a black box

---

## ✨ Features

* **Manual Input**: Enter commit metrics and get instant predictions
* **Risk Prediction**: Clear HIGH / LOW defect risk output
* **SHAP Visualizations**:

  * Waterfall plot (individual prediction explanation)
  * Feature importance (global view)
* **Model Reliability**:

  * Built using optimized features and cross-validation pipelines

---

## 📌 Notes

* No additional setup is required beyond installing dependencies
* The app is designed to be lightweight, fast, and easy to run locally
* Focus is on combining **prediction accuracy + interpretability** in one interface
