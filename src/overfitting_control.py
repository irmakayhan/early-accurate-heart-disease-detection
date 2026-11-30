import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, Dropout, BatchNormalization, Add, Activation, Multiply, Concatenate, Reshape, Flatten, MultiHeadAttention
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.losses import BinaryCrossentropy
import warnings
import ssl

# --- SECURITY BYPASS ---
try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context
warnings.filterwarnings('ignore')

# 1. LOAD DATA & HYBRID STRUCTURE
columns = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'target']
urls = {
    "Cleveland": "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data",
    "Hungary": "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.hungarian.data",
    "Switzerland": "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.switzerland.data",
    "VA": "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.va.data"
}

datasets = [pd.read_csv(url, names=columns, na_values='?').assign(target=lambda x: x['target'].apply(lambda y: 1 if y > 0 else 0)) for url in urls.values()]
hybrid_df = pd.concat(datasets, ignore_index=True)
X, y = hybrid_df.drop('target', axis=1).values, hybrid_df['target'].values

# 2. DATA SPLITTING & LEAKAGE-FREE SCALING
X_train_raw, X_test_raw, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

imputer = SimpleImputer(strategy='median')
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(imputer.fit_transform(X_train_raw))
X_test_scaled = scaler.transform(imputer.transform(X_test_raw))

# 3. TRANSFORMER ARCHITECTURE
def squeeze_and_excitation(tensor, ratio=8):
    init = tensor
    se = Dense(init.shape[-1] // ratio, activation='relu')(init)
    se = Dense(init.shape[-1], activation='sigmoid')(se)
    return Multiply()([init, se])

inputs = Input(shape=(X_train_scaled.shape[1],))
deep = BatchNormalization()(Dense(256, activation='swish')(inputs))
deep = Dropout(0.4)(BatchNormalization()(Dense(256, activation='swish')(deep)))
deep = squeeze_and_excitation(deep)
reshaped = Reshape((1, deep.shape[-1]))(deep)
attn = Flatten()(MultiHeadAttention(num_heads=8, key_dim=64, dropout=0.2)(reshaped, reshaped))
merged = Concatenate()([Dense(64, activation='linear')(inputs), deep, attn])
final = Dropout(0.3)(Activation('swish')(BatchNormalization()(Dense(128, kernel_regularizer=tf.keras.regularizers.l2(0.001))(merged))))
outputs = Dense(1, activation='sigmoid')(final)

model = Model(inputs=inputs, outputs=outputs)
model.compile(optimizer=tf.keras.optimizers.Nadam(learning_rate=0.0005), loss=BinaryCrossentropy(label_smoothing=0.05), metrics=['accuracy'])

# 4. TRAINING
history = model.fit(X_train_scaled, y_train, validation_data=(X_test_scaled, y_test), 
                    epochs=150, batch_size=32, callbacks=[EarlyStopping(monitor='val_loss', patience=30, restore_best_weights=True)], verbose=0)

# 5. ACADEMIC OVERFITTING ANALYSIS PLOT
plt.figure(figsize=(10, 6))
plt.plot(history.history['loss'], label='Training Loss', color='#2980b9', linewidth=2)
plt.plot(history.history['val_loss'], label='Validation Loss', color='#c0392b', linewidth=2)
plt.title('Fig 11. Learning Curve: Overfitting Analysis (Tabular Transformer)', fontsize=14, fontweight='bold', pad=15)
plt.xlabel('Epochs', fontsize=12, fontweight='bold')
plt.ylabel('Loss (Binary Crossentropy)', fontsize=12, fontweight='bold')
plt.legend(loc="upper right", fontsize=11)
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.savefig("Fig11_Overfitting_Analysis.png", dpi=300)
print("✅ ACADEMIC OVERFITTING ANALYSIS CHART GENERATED!")