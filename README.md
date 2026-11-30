# ❤️ Early and Accurate Detection of Heart Disease

A Machine Learning and Deep Learning Based Approach for Heart Disease Prediction, Model Optimization, and Explainable AI.

## 📌 Project Overview

This project focuses on the early detection of heart disease using machine learning and deep learning techniques. It explores different modeling approaches, feature selection strategies, model optimization, and explainable artificial intelligence (XAI) methods to investigate predictive performance and model interpretability.

The project also addresses important challenges in machine learning, including data leakage, overfitting, and model generalization.

## 🎯 Project Objectives

- Develop predictive models for heart disease detection.
- Compare different machine learning and deep learning approaches.
- Perform feature selection and model optimization.
- Analyze model predictions using Explainable AI techniques.
- Investigate potential data leakage and overfitting.
- Evaluate model performance through multiple experimental analyses.

## 🧠 Methodology

The project is organized into several stages:

### 1. Data Preprocessing
- Data preparation and preprocessing.
- Dataset comparison and analysis.
- Preparation of data for model training.

### 2. Machine Learning Models
The project includes experiments involving:

- Random Forest
- XGBoost
- LightGBM
- Stacking Ensemble Learning

### 3. Deep Learning
Deep learning approaches are explored and evaluated as part of the predictive modeling process.

### 4. Feature Selection and Explainable AI
Feature selection and model interpretability are investigated using SHAP (SHapley Additive exPlanations).

The analysis includes:
- Global feature importance
- SHAP summary analysis
- Feature interaction analysis
- Feature dependence analysis
- Cohort-based decision analysis
- Local prediction explanations

### 5. Model Validation and Reliability
Additional experiments focus on:
- Cross-validation optimization
- Data leakage control
- Overfitting analysis
- Predictive uncertainty analysis

## 📊 Results and Visualizations

The project includes visual evaluations and experimental outputs such as:

- Confusion matrices
- ROC curves
- Precision-Recall curves
- SHAP visualizations
- Feature importance analysis
- Model optimization results
- Overfitting analysis
- Monte Carlo Dropout uncertainty analysis

## 🛠️ Technologies and Libraries

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- LightGBM
- Matplotlib
- Seaborn
- SHAP

*Library versions and additional dependencies are listed in `requirements.txt`.*

## 📁 Repository Structure

```text
Heart-Disease-GitHub/
│
├── dataset/
│
├── src/
│   ├── 1_data_preprocessing.py
│   ├── 2_model_training.py
│   ├── 3_deep_learning.py
│   ├── comparison_datasets.py
│   ├── 4_feature_selection_ve_shap.py
│   ├── leakagecontrol.py
│   └── overfitting_control.py
│
├── results/
│   ├── confusion_matrices/
│   ├── shap_analysis/
│   ├── model_comparisons/
│   └── performance_metrics/
│
├── docs/
│   ├── Project_Paper
│   └── Project_Report.docx
│
├── README.md
├── requirements.txt
└── .gitignore
```

## 🚀 Installation and Usage

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
```

### 2. Navigate to the Project Directory

```bash
cd YOUR-REPOSITORY
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Project

Run the Python scripts in the appropriate order according to their dependencies and dataset requirements.

## 📄 Documentation

Additional project documentation, research materials, experimental results, and visualizations are available in the `docs/` and `results/` directories.

## ⚠️ Disclaimer

This project is developed for educational and research purposes only. Its predictions should not be considered a medical diagnosis or a substitute for professional medical advice.

## 👩‍💻 Project

**Early and Accurate Detection of Heart Disease**

Machine Learning | Deep Learning | Explainable AI | Healthcare Analytics
