"""
SOIL-SENSE AI — Modul Fisika Tanah (shared)
===========================================
Modul ini menjadi SATU sumber kebenaran (single source of truth) untuk logika
fisika tanah yang dipakai bersama oleh:

  1. train_model.py  -> membangkitkan dataset sintetis + melatih model ML
  2. main.py         -> simulasi profil penusukan penetrometer (endpoint
                        /api/simulate-probe) dan pelabelan riwayat

Logika fisika yang dimodelkan:
  * Lapisan bajak (plow pan / hardpan) umumnya terbentuk pada kedalaman
    15-30 cm (puncak sekitar 22.5 cm) akibat tekanan olah tanah berulang.
  * Kadar air sangat memengaruhi pembacaan resistensi penetrasi: tanah kering
    menjadi lebih keras (resistensi naik), tanah lembap lebih lunak.
  * Resistensi juga naik seiring bertambahnya kedalaman (efek beban/overburden).
"""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# Konstanta domain agronomi
# ---------------------------------------------------------------------------

# Jenis tanah yang didukung (kategori untuk model)
JENIS_TANAH_LIST = ["Lempung", "Liat", "Berpasir"]

# Resistensi dasar tiap jenis tanah pada kondisi "gembur" (MPa).
# Liat paling padat, Berpasir paling mudah ditembus.
BASE_RESISTENSI = {
    "Berpasir": 0.65,
    "Lempung": 1.25,
    "Liat": 1.85,
}

# Nama kolom fitur (harus konsisten antara training dan serving)
NUMERIC_FEATURES = ["kedalaman_cm", "kelembapan_persen", "resistensi_mpa"]
CATEGORICAL_FEATURES = ["jenis_tanah"]

# Kelas pemadatan tanah
CLASS_LABELS = {
    0: "Gembur (Optimal)",
    1: "Kompaksi Sedang",
    2: "Kompaksi Kritis (Hardpan)",
}

CLASS_RECOMMENDATIONS = {
    0: "Pertahankan pola tanam & olah tanah minimum.",
    1: "Terapkan Bio-tillage / tanaman penutup tanah berakar dalam (Cover Crop).",
    2: "Lakukan pembajakan dalam presisi (Subsoiling) pada kedalaman terdeteksi.",
}

# Warna indikator status (dipakai frontend & peta Leaflet)
CLASS_COLORS = {
    0: "#10b981",  # emerald  -> aman
    1: "#f59e0b",  # amber    -> waspada
    2: "#ef4444",  # red      -> kritis
}

# Ambang batas kritis (MPa) — garis referensi pada grafik profil tanah
AMBANG_KRITIS_MPA = 2.0

# Rentang kedalaman plow pan (cm)
PLOW_PAN_MIN = 15.0
PLOW_PAN_PEAK = 22.5
PLOW_PAN_MAX = 30.0
PLOW_PAN_SIGMA = 5.0


# ---------------------------------------------------------------------------
# Fungsi simulasi fisika
# ---------------------------------------------------------------------------

def simulate_resistance(
    kedalaman_cm: float,
    kelembapan_persen: float,
    jenis_tanah: str,
    intensitas_plow_pan: float,
    rng: np.random.Generator | None = None,
) -> float:
    """Menghitung estimasi resistensi penetrasi (MPa) pada satu titik ukur.

    Parameters
    ----------
    kedalaman_cm : kedalaman penetrasi (cm)
    kelembapan_persen : kadar air tanah (%)
    jenis_tanah : salah satu dari ``JENIS_TANAH_LIST``
    intensitas_plow_pan : kekuatan lapisan bajak (0.0 - ~2.5 MPa)
    rng : generator acak (opsional) untuk menambahkan noise sensor
    """
    base = BASE_RESISTENSI.get(jenis_tanah, BASE_RESISTENSI["Lempung"])

    # Efek kelembapan: kering (10%) -> faktor 1.30, basah (45%) -> faktor 0.70
    moisture_factor = 1.30 - 0.60 * (kelembapan_persen - 10.0) / 35.0

    # Efek kedalaman (beban/overburden meningkat mulai 10 cm)
    depth_factor = 1.0 + 0.010 * max(0.0, kedalaman_cm - 10.0)

    resistensi = base * moisture_factor * depth_factor

    # Kontribusi lapisan bajak (plow pan) berbentuk kurva Gaussian di 15-30 cm
    resistensi += intensitas_plow_pan * np.exp(
        -((kedalaman_cm - PLOW_PAN_PEAK) ** 2) / (2.0 * PLOW_PAN_SIGMA ** 2)
    )

    # Noise pengukuran sensor
    if rng is not None:
        resistensi += rng.normal(0.0, 0.12)

    return float(np.clip(resistensi, 0.3, 5.0))


def classify_resistance(resistensi_mpa: float, rng: np.random.Generator | None = None) -> int:
    """Mengubah nilai resistensi menjadi kelas pemadatan (0/1/2).

    Sedikit noise ditambahkan agar batas kelas tidak terpisah sempurna
    (meniru ambiguitas pengukuran di lapangan, sehingga model ML realistis).
    """
    nilai = resistensi_mpa
    if rng is not None:
        nilai += rng.normal(0.0, 0.10)

    if nilai < 1.6:
        return 0
    if nilai < 2.8:
        return 1
    return 2


def estimate_yield_loss(kelas: int, resistensi_mpa: float) -> float:
    """Estimasi penurunan hasil panen (%) akibat pemadatan.

    Model sederhana & transparan: nilai dasar per kelas, dikoreksi oleh
    besarnya resistensi terukur. Dibatasi pada rentang 0-60 %.
    """
    dasar = {0: 2.0, 1: 14.0, 2: 32.0}
    koreksi = (resistensi_mpa - 2.0) * 6.0
    return float(np.clip(dasar.get(kelas, 0.0) + koreksi, 0.0, 60.0))


def health_index(kelas: int) -> float:
    """Skor kesehatan tanah per titik (0-100) berdasarkan kelas pemadatan."""
    return {0: 100.0, 1: 60.0, 2: 20.0}.get(kelas, 50.0)
