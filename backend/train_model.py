"""
SOIL-SENSE AI — Pelatihan Model Prediksi Pemadatan Tanah
========================================================
Script ini:
  1. Membangkitkan dataset SINTETIS realistis (1.000 sampel) berdasarkan
     parameter agronomi tanah + logika fisika tanah (lihat soil_physics.py).
  2. Melatih model RandomForestClassifier untuk mengklasifikasikan tingkat
     pemadatan tanah ke dalam 3 kelas:
        0 = Gembur (Optimal)
        1 = Kompaksi Sedang
        2 = Kompaksi Kritis (Hardpan)
  3. Menyimpan model sebagai 'soil_compaction_model.pkl'
  4. Menampilkan akurasi, classification report, confusion matrix, dan
     feature importance di terminal.

Cara menjalankan:
    python train_model.py
"""

from __future__ import annotations

import os

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from soil_physics import (
    CATEGORICAL_FEATURES,
    CLASS_LABELS,
    JENIS_TANAH_LIST,
    NUMERIC_FEATURES,
    classify_resistance,
    simulate_resistance,
)

RANDOM_STATE = 42
N_SAMPLES = 1000
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "soil_compaction_model.pkl")


# ---------------------------------------------------------------------------
# 1. Pembangkitan dataset sintetis
# ---------------------------------------------------------------------------

def generate_dataset(n_samples: int = N_SAMPLES, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Membangkitkan dataset sintetis pemadatan tanah yang realistis.

    Dataset meniru kondisi beberapa "petak lahan" di Indonesia dengan
    intensitas pemadatan (plow pan) yang berbeda-beda.
    """
    rng = np.random.default_rng(seed)
    rows: list[dict] = []

    for _ in range(n_samples):
        # Komposisi jenis tanah (Lempung lebih dominan di lahan pertanian)
        jenis = str(rng.choice(JENIS_TANAH_LIST, p=[0.40, 0.30, 0.30]))

        # Parameter sensor
        kedalaman = float(rng.uniform(5.0, 45.0))
        kelembapan = float(rng.uniform(10.0, 45.0))

        # Intensitas lapisan bajak (plow pan) per petak lahan:
        # 40% lahan tergolong ringan, 35% sedang, 25% berat.
        u = float(rng.random())
        if u < 0.40:
            intensitas = float(rng.uniform(0.05, 0.55))
        elif u < 0.75:
            intensitas = float(rng.uniform(0.55, 1.50))
        else:
            intensitas = float(rng.uniform(1.50, 2.50))

        resistensi = simulate_resistance(kedalaman, kelembapan, jenis, intensitas, rng)
        label = classify_resistance(resistensi, rng)

        rows.append(
            {
                "kedalaman_cm": round(kedalaman, 2),
                "kelembapan_persen": round(kelembapan, 2),
                "resistensi_mpa": round(resistensi, 3),
                "jenis_tanah": jenis,
                "kelas": label,
            }
        )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 2. Membangun & melatih pipeline
# ---------------------------------------------------------------------------

def build_pipeline() -> Pipeline:
    """Membangun pipeline preprocessing + RandomForestClassifier.

    Pipeline disimpan utuh (termasuk encoder) sehingga saat serving
    (main.py) cukup memanggil ``pipeline.predict`` pada DataFrame mentah.
    """
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )

    classifier = RandomForestClassifier(
        n_estimators=300,
        max_depth=14,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    return Pipeline(steps=[("preprocessor", preprocessor), ("classifier", classifier)])


def main() -> None:
    print("=" * 70)
    print(" SOIL-SENSE AI — Pelatihan Model Klasifikasi Pemadatan Tanah")
    print("=" * 70)

    # 1. Dataset
    print(f"\n[1/4] Membangkitkan {N_SAMPLES} sampel dataset sintetis...")
    df = generate_dataset()
    distribusi = df["kelas"].value_counts().sort_index()
    print("      Distribusi kelas:")
    for kelas, jumlah in distribusi.items():
        print(f"        - Kelas {kelas} ({CLASS_LABELS[kelas]}): {jumlah} sampel")

    # 2. Split data
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df["kelas"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    print(f"\n[2/4] Split data -> latih: {len(X_train)} | uji: {len(X_test)}")

    # 3. Latih model
    print("\n[3/4] Melatih RandomForestClassifier...")
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    # 4. Evaluasi
    y_pred = pipeline.predict(X_test)
    akurasi = accuracy_score(y_test, y_pred)

    print("\n[4/4] Evaluasi model")
    print("-" * 70)
    print(f"  Akurasi Uji : {akurasi * 100:.2f} %")
    print("-" * 70)
    print("  Classification Report:")
    report = classification_report(
        y_test,
        y_pred,
        target_names=[CLASS_LABELS[i] for i in sorted(CLASS_LABELS)],
        digits=3,
        zero_division=0,
    )
    for line in report.splitlines():
        print("    " + line)

    print("\n  Confusion Matrix (baris = aktual, kolom = prediksi):")
    cm = confusion_matrix(y_test, y_pred)
    header = "        " + "".join(f"Pred {i:<6}" for i in range(len(cm)))
    print("    " + header)
    for i, row in enumerate(cm):
        print("    Aktual " + str(i) + "  " + "".join(f"{v:<10}" for v in row))

    # Feature importance
    print("\n  Feature Importance:")
    fitur = pipeline.named_steps["preprocessor"].get_feature_names_out()
    penting = pipeline.named_steps["classifier"].feature_importances_
    for nama, bobot in sorted(zip(fitur, penting), key=lambda x: x[1], reverse=True):
        nama_bersih = nama.replace("num__", "").replace("cat__jenis_tanah_", "jenis_tanah=")
        print(f"    - {nama_bersih:<28}: {bobot * 100:5.1f} %")

    # Simpan model
    joblib.dump(pipeline, MODEL_PATH)
    print("\n" + "=" * 70)
    print(f"  Model berhasil disimpan -> {MODEL_PATH}")
    print("  Jalankan 'uvicorn main:app --reload' untuk memulai REST API.")
    print("=" * 70)


if __name__ == "__main__":
    main()
