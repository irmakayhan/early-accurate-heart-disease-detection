import pandas as pd
import numpy as np
import time
import warnings
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.linear_model import BayesianRidge
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import PolynomialFeatures, PowerTransformer
import urllib.request
warnings.filterwarnings('ignore')

if __name__ == '__main__':
    print(" AŞAMA 1: ENDÜSTRİYEL VERİ MÜHENDİSLİĞİ VE İLERİ ÖN İŞLEME BAŞLIYOR ")
    print("DİKKAT: MICE ve Isolation Forest algoritmaları devrededir. İşlem uzun sürebilir...\n")
    start_total_time = time.time()

    # 1. Verileri Doğrudan İnternetten Çekme ve Etiketleme
    print("1/6: Orijinal UCI sunucularından veriler çekiliyor ve Hastane Kaynakları etiketleniyor...")
    url_cleveland = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
    url_hungary = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.hungarian.data"
    url_switzerland = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.switzerland.data"
    url_va = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.va.data"

    columns = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 
               'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'target']

    df_cleveland = pd.read_csv(url_cleveland, names=columns, na_values='?')
    df_hungary = pd.read_csv(url_hungary, names=columns, na_values='?')
    df_switzerland = pd.read_csv(url_switzerland, names=columns, na_values='?')
    df_va = pd.read_csv(url_va, names=columns, na_values='?')

    # Kralın İsteği: Hastane adlarını kaybetmiyoruz, modele özellik olarak veriyoruz!
    df_cleveland['dataset_source'] = 'Cleveland'
    df_hungary['dataset_source'] = 'Hungary'
    df_switzerland['dataset_source'] = 'Switzerland'
    df_va['dataset_source'] = 'Long_Beach_VA'

    df_hybrid = pd.concat([df_cleveland, df_hungary, df_switzerland, df_va], ignore_index=True)
    
    # Hedef Değişkeni Binary (İkili) Yapma
    df_hybrid['target'] = df_hybrid['target'].apply(lambda x: 1 if x > 0 else 0)

    # Hastane adlarını Machine Learning'in anlayacağı 0-1 (One-Hot Encoding) formatına çevirme
    df_hybrid = pd.get_dummies(df_hybrid, columns=['dataset_source'], drop_first=False, dtype=int)

    # 2. MICE Algoritması ile İleri Seviye Eksik Veri Tahmini
    print("2/6: MICE (Multivariate Imputation by Chained Equations) ile eksik veriler Bayesian algoritmalarıyla tahmin ediliyor...")
    mice_start = time.time()
    
    # Hedef değişkeni ayırarak impute ediyoruz ki "Veri Sızıntısı (Data Leakage)" olmasın
    target_col = df_hybrid['target']
    df_features = df_hybrid.drop('target', axis=1)
    
    imputer = IterativeImputer(estimator=BayesianRidge(), max_iter=20, random_state=42, tol=1e-3)
    df_imputed_array = imputer.fit_transform(df_features)
    df_imputed = pd.DataFrame(df_imputed_array, columns=df_features.columns)
    
    print(f"     MICE tamamlandı. (Süre: {time.time() - mice_start:.2f} sn)")

    # 3. İleri Seviye Özellik Mühendisliği (Klinik Bilgi Entegrasyonu)
    print("3/6: Tıbbi ve Klinik alan bilgisiyle (Domain Knowledge) yeni özellikler üretiliyor...")
    # Maksimum Kalp Ritmi Rezervi (Teorik Max Nabız 220 - Yaş)
    df_imputed['hr_reserve'] = (220 - df_imputed['age']) - df_imputed['thalach']
    # Yaş ve Tansiyon Etkileşimi (Damar Sertliği İndeksi)
    df_imputed['arterial_stiffness_proxy'] = df_imputed['age'] * df_imputed['trestbps'] / 100
    # Şiddetli Risk Skoru
    df_imputed['severe_risk_score'] = df_imputed['age'] * df_imputed['chol'] / df_imputed['thalach']

    # 4. Isolation Forest ile Anomali ve Aykırı Değer Tespiti
    print("4/6: Isolation Forest Yapay Zeka algoritması ile tehlikeli aykırı değerler analiz ediliyor...")
    iso_forest = IsolationForest(n_estimators=300, contamination=0.05, random_state=42, n_jobs=-1)
    # Anomali olanlara -1, normallere 1 verir. Bu bilgiyi de modele "anormal_hasta_mi" olarak ekliyoruz
    outlier_labels = iso_forest.fit_predict(df_imputed)
    df_imputed['is_anomaly'] = np.where(outlier_labels == -1, 1, 0)

    # 5. Polinom Genişletme (Polynomial Features)
    print("5/6: Matematiksel özellik matrisi Polinom Genişletme (Degree=2) ile devasa boyutlara çıkarılıyor...")
    poly_cols = ['age', 'trestbps', 'chol', 'thalach']
    poly = PolynomialFeatures(degree=2, include_bias=False, interaction_only=True)
    poly_features = poly.fit_transform(df_imputed[poly_cols])
    
    # Yeni isimleri alıp ana tabloya ekliyoruz
    poly_feature_names = poly.get_feature_names_out(poly_cols)
    poly_df = pd.DataFrame(poly_features, columns=[f"Poly_{name.replace(' ', '_')}" for name in poly_feature_names])
    
    # Orijinal kolonlarla çakışmamak için var olanları düşürüp yenilerini ekliyoruz
    df_imputed = df_imputed.drop(poly_cols, axis=1)
    df_imputed = pd.concat([df_imputed, poly_df], axis=1)

    # 6. Yeo-Johnson Power Transform (İstatiksel Normalleştirme)
    print("6/6: Yeo-Johnson Algoritması ile tüm özellikler Gauss (Normal) dağılımına zorlanıyor...")
    # Sadece sayısal/sürekli değişkenleri dönüştürüyoruz, 0-1 olanları (OHE ve Binary) ellemiyoruz
    binary_cols = [col for col in df_imputed.columns if df_imputed[col].nunique() <= 2]
    continuous_cols = [col for col in df_imputed.columns if col not in binary_cols]

    pt = PowerTransformer(method='yeo-johnson', standardize=False)
    df_imputed[continuous_cols] = pt.fit_transform(df_imputed[continuous_cols])

    # Hedef değişkeni tekrar veri setine ekleme
    df_imputed['target'] = target_col

    # Sona Saklanan Şov: Kayıt
    df_imputed.to_csv("advanced_hybrid_dataset.csv", index=False)
    
    total_time = time.time() - start_total_time
    print("\n" + "="*80)
    print("🎉 ENDÜSTRİYEL VERİ MÜHENDİSLİĞİ BAŞARIYLA TAMAMLANDI! 🎉")
    print("="*80)
    print(f"Toplam Geçen Süre: {total_time:.2f} Saniye")
    print(f"Orijinal Özellik Sayısı: 13")
    print(f"Genişletilmiş Yeni Özellik Sayısı: {len(df_imputed.columns) - 1}")
    print("Hastane kaynakları başarıyla One-Hot Encoding ile sisteme entegre edildi.")
    print("Yeni devasa veri setiniz 'advanced_hybrid_dataset.csv' olarak kaydedildi.")
    print("Şimdi diğer aşamalara geçip bu canavarı eğitmeye başlayabilirsiniz!")