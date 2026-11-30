import pandas as pd
import numpy as np
import time
import warnings
import matplotlib.pyplot as plt
import seaborn as sns

# Sklearn & Advanced Models
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import RobustScaler
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, roc_curve, auc, precision_recall_curve, average_precision_score

# SOTA (State of the Art) Algorithms
import xgboost as xgb
import lightgbm as lgb

# Data Leakage Prevention Pipeline and SMOTE (Conference Paper Standard)
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE

warnings.filterwarnings('ignore')

if __name__ == '__main__':
    print(" STAGE 2: INDUSTRY STANDARD MODEL TRAINING AND STACKING BEGINS ")
    print("WARNING: XGBoost, LightGBM, SMOTE, and 10-Fold CV are active. Your PC will be pushed to its limits...\n")

    # 1. Loading the Data
    df = pd.read_csv("advanced_hybrid_dataset.csv")
    X = df.drop('target', axis=1)
    y = df['target']

    # Locking the test set from the start (Will never see SMOTE or Scaler, remains fully independent)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # Using outlier-resistant RobustScaler instead of StandardScaler
    scaler = RobustScaler()
    X_test_scaled = scaler.fit_transform(X_test)

    # Heavy 10-Fold CV for Academic Paper
    cv_strategy = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    
    models_to_evaluate = {}
    all_results = []
    
    # Memory for Visuals Reviewers Want to See
    roc_data = {}
    pr_data = {}

    print("Model optimizations are starting. This process will take a long time...\n")

    # ---------------------------------------------------------
    # 1. RANDOM FOREST (Deep Trees)
    # ---------------------------------------------------------
    print("1/4: Optimizing Random Forest + SMOTE Pipeline...")
    start_time = time.time()
    rf_pipeline = Pipeline([
        ('smote', SMOTE(random_state=42)),
        ('scaler', RobustScaler()),
        ('rf', RandomForestClassifier(random_state=42, class_weight='balanced'))
    ])
    rf_params = {
        'rf__n_estimators': [200, 500],
        'rf__max_depth': [10, 20, None],
        'rf__min_samples_leaf': [1, 2, 4]
    }
    rf_grid = GridSearchCV(rf_pipeline, rf_params, cv=cv_strategy, scoring='roc_auc', n_jobs=-1, verbose=1)
    rf_grid.fit(X_train, y_train)
    rf_time = time.time() - start_time
    models_to_evaluate["1_Random_Forest_Opt"] = (rf_grid.best_estimator_, rf_time)
    print(f"    [+] RF Complete. Score: {rf_grid.best_score_:.4f} (Time: {rf_time/60:.2f} min)\n")

    # ---------------------------------------------------------
    # 2. XGBOOST (Kaggle Champion)
    # ---------------------------------------------------------
    print("2/4: Optimizing eXtreme Gradient Boosting (XGBoost)...")
    start_time = time.time()
    xgb_pipeline = Pipeline([
        ('smote', SMOTE(random_state=42)),
        ('scaler', RobustScaler()),
        ('xgb', xgb.XGBClassifier(eval_metric='logloss', random_state=42, use_label_encoder=False, verbosity=0))
    ])
    xgb_params = {
        'xgb__n_estimators': [200, 400],
        'xgb__learning_rate': [0.01, 0.05, 0.1],
        'xgb__max_depth': [3, 5, 7],
        'xgb__subsample': [0.8, 1.0]
    }
    xgb_grid = GridSearchCV(xgb_pipeline, xgb_params, cv=cv_strategy, scoring='roc_auc', n_jobs=-1, verbose=1)
    xgb_grid.fit(X_train, y_train)
    xgb_time = time.time() - start_time
    models_to_evaluate["2_XGBoost_Opt"] = (xgb_grid.best_estimator_, xgb_time)
    print(f"    [+] XGBoost Complete. Score: {xgb_grid.best_score_:.4f} (Time: {xgb_time/60:.2f} min)\n")

    # ---------------------------------------------------------
    # 3. LIGHTGBM (Microsoft's Monster)
    # ---------------------------------------------------------
    print("3/4: Optimizing LightGBM (LGBM)...")
    start_time = time.time()
    lgb_pipeline = Pipeline([
        ('smote', SMOTE(random_state=42)),
        ('scaler', RobustScaler()),
        ('lgb', lgb.LGBMClassifier(random_state=42, n_jobs=1, verbose=-1)) # N_jobs=1 in pipeline for gridsearch
    ])
    lgb_params = {
        'lgb__n_estimators': [200, 400],
        'lgb__learning_rate': [0.01, 0.05],
        'lgb__num_leaves': [31, 50, 100]
    }
    lgb_grid = GridSearchCV(lgb_pipeline, lgb_params, cv=cv_strategy, scoring='roc_auc', n_jobs=-1, verbose=1)
    lgb_grid.fit(X_train, y_train)
    lgb_time = time.time() - start_time
    models_to_evaluate["3_LightGBM_Opt"] = (lgb_grid.best_estimator_, lgb_time)
    print(f"    [+] LightGBM Complete. Score: {lgb_grid.best_score_:.4f} (Time: {lgb_time/60:.2f} min)\n")

    # ---------------------------------------------------------
    # 4. TIER-2 META MODEL: ADVANCED STACKING (MASTERMIND)
    # ---------------------------------------------------------
    print("4/4: Building 'Stacking Ensemble' meta-model from the best SOTA models...")
    start_time = time.time()
    
    # Extracting the best estimators from Pipeline and passing them to Stacking
    estimators = [
        ('rf', rf_grid.best_estimator_.named_steps['rf']),
        ('xgb', xgb_grid.best_estimator_.named_steps['xgb']),
        ('lgb', lgb_grid.best_estimator_.named_steps['lgb'])
    ]
    
    # Stacking Pipeline (Protected Against Data Leakage again)
    stacking_pipeline = Pipeline([
        ('smote', SMOTE(random_state=42)),
        ('scaler', RobustScaler()),
        ('stack', StackingClassifier(
            estimators=estimators, 
            final_estimator=LogisticRegression(C=0.1, class_weight='balanced'), 
            cv=10, 
            n_jobs=-1,
            passthrough=True # Feed the original data to the meta-model as well!
        ))
    ])
    
    stacking_pipeline.fit(X_train, y_train)
    stack_time = time.time() - start_time
    models_to_evaluate["4_Stacking_Meta_Model"] = (stacking_pipeline, stack_time)
    print(f"    [+] Stacking Complete. (Time: {stack_time/60:.2f} min)\n")

    # ---------------------------------------------------------
    # METRICS, MATRICES AND PUBLICATION-READY CURVES
    # ---------------------------------------------------------
    print("Models are facing the test data and academic charts are being rendered...")

    for model_name, (model, training_time) in models_to_evaluate.items():
        # Predictions (Providing raw test data since Pipeline is used)
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]

        # Basic Metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_pred_proba)

        all_results.append({
            "Paper Model Name": model_name.replace('_', ' '),
            "Accuracy": acc, "Precision": prec, "Recall": rec, "F1-Score": f1, "ROC-AUC": roc_auc,
            "Training Time (min)": training_time / 60
        })

        # Storing ROC and PR Curve Data
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        roc_data[model_name] = (fpr, tpr, roc_auc)
        
        precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
        pr_auc = average_precision_score(y_test, y_pred_proba)
        pr_data[model_name] = (recall, precision, pr_auc)

        # Individual Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(6,5))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Purples" if "Stacking" in model_name else "Blues", 
                    annot_kws={"size": 16}, cbar=False)
        plt.title(f"{model_name.replace('_', ' ')}\nConfusion Matrix", fontweight='bold', fontsize=14)
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.savefig(f"{model_name}_confusion_matrix.png", bbox_inches='tight', dpi=300)
        plt.close()

    # --- COMBINED ROC CURVE (STAR OF THE PAPER) ---
    plt.figure(figsize=(10, 8))
    colors = ['blue', 'green', 'orange', 'red']
    for (model_name, (fpr, tpr, auc_score)), color in zip(roc_data.items(), colors):
        lw = 3 if "Stacking" in model_name else 2
        plt.plot(fpr, tpr, color=color, lw=lw, label=f'{model_name.replace("_", " ")} (AUC = {auc_score:.3f})')
    
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate (1 - Specificity)', fontsize=12, fontweight='bold')
    plt.ylabel('True Positive Rate (Sensitivity)', fontsize=12, fontweight='bold')
    plt.title('Combined ROC Curve (Receiver Operating Characteristic)', fontsize=16, fontweight='bold')
    plt.legend(loc="lower right", fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.savefig("Paper_Combined_ROC_Curve.png", bbox_inches='tight', dpi=300)
    plt.close()

    # --- COMBINED PRECISION-RECALL CURVE (REVIEWERS' FAVORITE) ---
    plt.figure(figsize=(10, 8))
    for (model_name, (rec, prec, pr_auc_score)), color in zip(pr_data.items(), colors):
        lw = 3 if "Stacking" in model_name else 2
        plt.plot(rec, prec, color=color, lw=lw, label=f'{model_name.replace("_", " ")} (PR-AUC = {pr_auc_score:.3f})')
    
    plt.xlabel('Recall (Sensitivity)', fontsize=12, fontweight='bold')
    plt.ylabel('Precision', fontsize=12, fontweight='bold')
    plt.title('Combined Precision-Recall Curve', fontsize=16, fontweight='bold')
    plt.legend(loc="lower left", fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.savefig("Paper_Combined_PR_Curve.png", bbox_inches='tight', dpi=300)
    plt.close()

    # Save to Excel
    results_df = pd.DataFrame(all_results).round(4)
    results_df.to_excel("Paper_Advanced_Metrics.xlsx", index=False)

    print("\n" + "="*80)
    print("🎓 CONFERENCE LEVEL MODEL TRAINING COMPLETED! 🎓")
    print("="*80)
    print(results_df.to_string(index=False))
    print("\nPublication-Ready Outputs Added to Your Folder:")
    print("1. 'Paper_Combined_ROC_Curve.png' -> The famous ROC chart where models compete.")
    print("2. 'Paper_Combined_PR_Curve.png' -> The mandatory PR chart for medical papers.")
    print("3. High-resolution (300 DPI) matrices and Excel table for each model.")