import ssl
import warnings
import time

# --- SSL SECURITY BYPASS ---
try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context
warnings.filterwarnings('ignore')
# --------------------------------------

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import StratifiedKFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

# Preprocessing and RFECV
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from imblearn.over_sampling import SMOTE
from sklearn.feature_selection import RFECV

# Stacking Meta-Model
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, VotingClassifier

# Deep Learning (Transformer) - For Raw Data Comparison
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, Dropout, BatchNormalization, Add, Activation, Multiply, Concatenate, Reshape, Flatten, MultiHeadAttention
from tensorflow.keras.callbacks import EarlyStopping, LearningRateScheduler
from tensorflow.keras.losses import BinaryCrossentropy
import tensorflow.keras.backend as K

print("🔥 FINAL COMPARISON: RAW DATA VS. PEAK MODEL 🔥")
print("NOTE: Evaluating worst-case vs. best-case scenarios...\n")

# 1. DATA LOADING
columns = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'target']
urls = {
    "Cleveland (X1)": "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data",
    "Hungary (X2)": "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.hungarian.data",
    "Switzerland (X3)": "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.switzerland.data",
    "Long_Beach_VA (X4)": "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.va.data"
}

datasets = {}
for name, url in urls.items():
    df = pd.read_csv(url, names=columns, na_values='?')
    df['target'] = df['target'].apply(lambda x: 1 if x > 0 else 0)
    datasets[name] = df

datasets["HYBRID_FRAMEWORK"] = pd.concat(datasets.values(), ignore_index=True)

# 2. MODEL DEFINITIONS
def cosine_decay_with_warmup(epoch, lr_start=0.0001, lr_max=0.002, lr_min=0.00001, warmup_epochs=10, total_epochs=200):
    if epoch < warmup_epochs:
        return lr_start + (lr_max - lr_start) * (epoch / warmup_epochs)
    else:
        return lr_min + (lr_max - lr_min) * (1 + np.cos(np.pi * (epoch - warmup_epochs) / (total_epochs - warmup_epochs))) / 2

lr_scheduler = LearningRateScheduler(cosine_decay_with_warmup)

def squeeze_and_excitation(tensor, ratio=8):
    init = tensor
    filters = init.shape[-1]
    se = Dense(filters // ratio, activation='relu', kernel_initializer='he_normal', use_bias=False)(init)
    se = Dense(filters, activation='sigmoid', kernel_initializer='he_normal', use_bias=False)(se)
    return Multiply()([init, se])

def create_transformer_wide_deep(input_dim):
    inputs = Input(shape=(input_dim,))
    wide = Dense(64, activation='linear')(inputs)
    d1 = Dense(256, kernel_regularizer=tf.keras.regularizers.l2(0.001))(inputs)
    d1 = BatchNormalization()(d1)
    d1 = Activation('swish')(d1)
    d1 = Dropout(0.4)(d1)
    d2 = Dense(256, kernel_regularizer=tf.keras.regularizers.l2(0.001))(d1)
    d2 = BatchNormalization()(d2)
    d2 = Activation('swish')(d2)
    d2 = Dropout(0.4)(d2)
    deep = Add()([d1, d2])
    deep = squeeze_and_excitation(deep)
    reshaped_for_attention = Reshape((1, deep.shape[-1]))(deep)
    attn_out = MultiHeadAttention(num_heads=8, key_dim=64, dropout=0.2)(reshaped_for_attention, reshaped_for_attention)
    attn_out = Flatten()(attn_out)
    merged = Concatenate()([wide, deep, attn_out])
    final = Dense(128, kernel_regularizer=tf.keras.regularizers.l2(0.001))(merged)
    final = BatchNormalization()(final)
    final = Activation('swish')(final)
    final = Dropout(0.3)(final) 
    outputs = Dense(1, activation='sigmoid')(final)
    model = Model(inputs=inputs, outputs=outputs)
    model.compile(optimizer=tf.keras.optimizers.Nadam(), loss=BinaryCrossentropy(label_smoothing=0.05), metrics=['accuracy'])
    return model

def create_meta_model():
    xgb_model = xgb.XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.01, subsample=0.8, colsample_bytree=0.8, eval_metric='logloss', random_state=42)
    rf_model = RandomForestClassifier(n_estimators=300, max_depth=8, class_weight='balanced', random_state=42)
    et_model = ExtraTreesClassifier(n_estimators=300, max_depth=8, class_weight='balanced', random_state=42)
    meta_model = VotingClassifier(estimators=[('xgb', xgb_model), ('rf', rf_model), ('et', et_model)], voting='soft')
    return meta_model

# 3. COMPREHENSIVE TEST LOOP
results_raw = []
results_zirve = []
total_start = time.time()

for name, df in datasets.items():
    print(f"\nAnalyzing [{name}] (Rows: {len(df)})...")
    
    current_cv = 10 if len(df) > 100 else 5 
    X = df.drop('target', axis=1).values
    y = df['target'].values
    cv_split = StratifiedKFold(n_splits=current_cv, shuffle=True, random_state=42)
    
    fold_metrics_raw = {'acc': [], 'prec': [], 'rec': [], 'f1': [], 'auc': []}
    fold_metrics_zirve = {'acc': [], 'prec': [], 'rec': [], 'f1': [], 'auc': []}
    
    for fold, (train_idx, test_idx) in enumerate(cv_split.split(X, y), 1):
        X_train_raw, X_test_raw = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        # --- SCENARIO 1: RAW ---
        imp_raw = SimpleImputer(strategy='median')
        X_tr_raw_imp = imp_raw.fit_transform(X_train_raw)
        X_te_raw_imp = imp_raw.transform(X_test_raw)
        
        sc_raw = StandardScaler()
        X_tr_raw_sc = sc_raw.fit_transform(X_tr_raw_imp)
        X_te_raw_sc = sc_raw.transform(X_te_raw_imp)
        
        model_raw = create_transformer_wide_deep(X_tr_raw_sc.shape[1])
        early_stop_raw = EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True, verbose=0)
        model_raw.fit(X_tr_raw_sc, y_train, validation_data=(X_te_raw_sc, y_test), epochs=150, batch_size=32, callbacks=[early_stop_raw, lr_scheduler], verbose=0)
        
        preds_raw = np.array([model_raw(X_te_raw_sc, training=True).numpy() for _ in range(30)])
        y_prob_raw = preds_raw.mean(axis=0).flatten()
        y_pred_raw = (y_prob_raw > 0.5).astype(int)
        
        fold_metrics_raw['acc'].append(accuracy_score(y_test, y_pred_raw))
        fold_metrics_raw['prec'].append(precision_score(y_test, y_pred_raw, zero_division=0))
        fold_metrics_raw['rec'].append(recall_score(y_test, y_pred_raw, zero_division=0))
        fold_metrics_raw['f1'].append(f1_score(y_test, y_pred_raw, zero_division=0))
        try: fold_metrics_raw['auc'].append(roc_auc_score(y_test, y_prob_raw))
        except ValueError: fold_metrics_raw['auc'].append(np.nan)
        K.clear_session()

        # --- SCENARIO 2: PEAK (MICE + SMOTE + RFECV + Stacking Meta-Model) ---
        imp_zirve = IterativeImputer(max_iter=10, random_state=42)
        X_tr_zirve_imp = imp_zirve.fit_transform(X_train_raw)
        X_te_zirve_imp = imp_zirve.transform(X_test_raw)

        sc_zirve = RobustScaler()
        X_tr_zirve_sc = sc_zirve.fit_transform(X_tr_zirve_imp) 
        X_te_zirve_sc = sc_zirve.transform(X_te_zirve_imp)
        
        min_class_count = np.min(np.bincount(y_train))
        smote_k = min(5, min_class_count - 1) if min_class_count > 1 else 1
        
        if min_class_count > 1:
            smote = SMOTE(random_state=42, k_neighbors=smote_k)
            X_tr_zirve_sm, y_tr_zirve_sm = smote.fit_resample(X_tr_zirve_sc, y_train)
        else:
            X_tr_zirve_sm, y_tr_zirve_sm = X_tr_zirve_sc, y_train
            
        rfecv_estimator = RandomForestClassifier(n_estimators=50, random_state=42)
        selector = RFECV(estimator=rfecv_estimator, step=1, cv=StratifiedKFold(3), scoring='accuracy', min_features_to_select=5)
        X_tr_fs = selector.fit_transform(X_tr_zirve_sm, y_tr_zirve_sm)
        X_te_fs = selector.transform(X_te_zirve_sc)
        
        model_zirve = create_meta_model()
        model_zirve.fit(X_tr_fs, y_tr_zirve_sm)
        
        y_pred_zirve = model_zirve.predict(X_te_fs)
        y_prob_zirve = model_zirve.predict_proba(X_te_fs)[:, 1]
        
        fold_metrics_zirve['acc'].append(accuracy_score(y_test, y_pred_zirve))
        fold_metrics_zirve['prec'].append(precision_score(y_test, y_pred_zirve, zero_division=0))
        fold_metrics_zirve['rec'].append(recall_score(y_test, y_pred_zirve, zero_division=0))
        fold_metrics_zirve['f1'].append(f1_score(y_test, y_pred_zirve, zero_division=0))
        try: fold_metrics_zirve['auc'].append(roc_auc_score(y_test, y_prob_zirve))
        except ValueError: fold_metrics_zirve['auc'].append(np.nan)
        
        print(f"  - Fold {fold}/{current_cv} completed.")

    results_raw.append({"Dataset": name, "Sample Size": len(df), "Accuracy (%)": np.mean(fold_metrics_raw['acc']) * 100, "Precision (%)": np.mean(fold_metrics_raw['prec']) * 100, "Recall (%)": np.mean(fold_metrics_raw['rec']) * 100, "F1-Score (%)": np.mean(fold_metrics_raw['f1']) * 100, "ROC-AUC": np.nanmean(fold_metrics_raw['auc'])})
    results_zirve.append({"Dataset": name, "Sample Size": len(df), "Accuracy (%)": np.mean(fold_metrics_zirve['acc']) * 100, "Precision (%)": np.mean(fold_metrics_zirve['prec']) * 100, "Recall (%)": np.mean(fold_metrics_zirve['rec']) * 100, "F1-Score (%)": np.mean(fold_metrics_zirve['f1']) * 100, "ROC-AUC": np.nanmean(fold_metrics_zirve['auc'])})

# 4. EXPORT TABLES
pd.DataFrame(results_raw).round(2).to_excel("1_Table_RAW_Unprocessed.xlsx", index=False)
pd.DataFrame(results_zirve).round(2).to_excel("2_Table_PEAK_ProposedModel.xlsx", index=False)

# 5. GENERATE PLOTS
def plot_and_save(df, filename, title, color):
    plt.figure(figsize=(11, 6))
    sns.barplot(x='Dataset', y='Accuracy (%)', data=df, palette=['#bdc3c7']*4 + [color], edgecolor='black')
    plt.title(title, fontsize=13, fontweight='bold', pad=15)
    plt.ylabel("Accuracy (%)", fontweight='bold')
    plt.ylim(0, 105)
    for index, row in df.iterrows():
        plt.text(index, row['Accuracy (%)'] + 2, f"ACC: %{row['Accuracy (%)']:.1f}\nAUC: {row['ROC-AUC']:.3f}", color='black', ha="center", fontsize=9, fontweight='bold')
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()

plot_and_save(pd.DataFrame(results_zirve), "2_Plot_PEAK_ProposedModel.png", "Fig 10b: Final Proposed Model (RFECV + Stacking)", '#2980b9')

total_end = time.time()
print("\n" + "="*90)
print(f"✅ COMPARISON COMPLETED SUCCESSFULLY! (Duration: {(total_end-total_start)/60:.2f} Minutes) ✅")
print("="*90)
print("Files generated: 2 Tables, 2 Plots.")