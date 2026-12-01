"""
SOIL-SENSE AI — REST API Prediksi Pemadatan Tanah
=================================================
Backend FastAPI yang melayani dashboard SOIL-SENSE AI.

Endpoint:
  GET  /api/health            -> status server & model
  GET  /api/meta              -> metadata kelas, ambang kritis, jenis tanah
  POST /api/predict           -> prediksi 1 titik ukur sensor
  POST /api/simulate-probe    -> simulasi penusukan penetrometer 0-40 cm
  GET  /api/history           -> riwayat pengukuran (terisi 15 data dummy)
  GET  /api/stats             -> ringkasan KPI untuk kartu dashboard
  GET  /api/soil-context      -> konteks iklim & tanah titik (Open-Meteo + SoilGrids)
  GET  /                      -> dashboard web (file statis /frontend)

Menjalankan:
    uvicorn main:app --reload --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import datetime as dt
import os
from typing import List, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from soil_context import konteks_lahan
from soil_physics import (
    AMBANG_KRITIS_MPA,
    CATEGORICAL_FEATURES,
    CLASS_COLORS,
    CLASS_LABELS,
    CLASS_RECOMMENDATIONS,
    JENIS_TANAH_LIST,
    NUMERIC_FEATURES,
    classify_resistance,
    estimate_yield_loss,
    health_index,
    simulate_resistance,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "soil_compaction_model.pkl")
FRONTEND_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", "frontend"))

# ---------------------------------------------------------------------------
# Pemuatan model
# ---------------------------------------------------------------------------
if not os.path.exists(MODEL_PATH):
    raise RuntimeError(
        "Model 'soil_compaction_model.pkl' tidak ditemukan.\n"
        "Jalankan dulu:  python train_model.py"
    )

MODEL = joblib.load(MODEL_PATH)
CLASS_ORDER = list(MODEL.classes_)  # [0, 1, 2]

# Riwayat pengukuran in-memory (cukup untuk demo/kompetisi)
HISTORY: List[dict] = []
MAX_HISTORY = 500


# ---------------------------------------------------------------------------
# Skema request/response
# ---------------------------------------------------------------------------
class PredictRequest(BaseModel):
    kedalaman_cm: float = Field(..., ge=0, le=60, description="Kedalaman penetrasi (cm)")
    kelembapan_persen: float = Field(..., ge=0, le=100, description="Kadar air tanah (%)")
    resistensi_mpa: float = Field(..., ge=0, le=10, description="Resistensi penetrasi (MPa)")
    jenis_tanah: str = Field("Lempung", description="Lempung | Liat | Berpasir")
    lat: Optional[float] = Field(None, description="Lintang titik ukur")
    lng: Optional[float] = Field(None, description="Bujur titik ukur")
    sumber: Optional[str] = Field("manual", description="manual | esp32 | simulasi")


class ProbeRequest(BaseModel):
    kelembapan_persen: float = Field(25.0, ge=0, le=100)
    jenis_tanah: str = Field("Lempung")
    intensitas_pemadatan: float = Field(
        1.4, ge=0.0, le=2.5, description="Kekuatan lapisan bajak/plow pan (MPa)"
    )
    lat: Optional[float] = None
    lng: Optional[float] = None


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------
def _validasi_jenis(jenis: str) -> str:
    for kandidat in JENIS_TANAH_LIST:
        if kandidat.lower() == str(jenis).strip().lower():
            return kandidat
    raise HTTPException(
        status_code=422,
        detail=f"jenis_tanah '{jenis}' tidak dikenal. Pilih salah satu: {', '.join(JENIS_TANAH_LIST)}",
    )


def _prediksi(kedalaman: float, kelembapan: float, resistensi: float, jenis: str) -> dict:
    """Menjalankan model dan menambah informasi agronomi."""
    fitur = pd.DataFrame(
        [
            {
                "kedalaman_cm": float(kedalaman),
                "kelembapan_persen": float(kelembapan),
                "resistensi_mpa": float(resistensi),
                "jenis_tanah": jenis,
            }
        ]
    )[NUMERIC_FEATURES + CATEGORICAL_FEATURES]

    proba = MODEL.predict_proba(fitur)[0]
    indeks_terbaik = int(np.argmax(proba))
    kelas = int(CLASS_ORDER[indeks_terbaik])
    confidence = float(proba[indeks_terbaik] * 100.0)

    return {
        "kelas": kelas,
        "label": CLASS_LABELS[kelas],
        "warna": CLASS_COLORS[kelas],
        "confidence": round(confidence, 2),
        "penurunan_hasil_persen": round(estimate_yield_loss(kelas, resistensi), 1),
        "indeks_kesehatan": health_index(kelas),
        "rekomendasi": CLASS_RECOMMENDATIONS[kelas],
        "probabilitas": {
            CLASS_LABELS[int(c)]: round(float(p) * 100.0, 2)
            for c, p in zip(CLASS_ORDER, proba)
        },
    }


def _catat_riwayat(rekaman: dict) -> None:
    HISTORY.append(rekaman)
    if len(HISTORY) > MAX_HISTORY:
        del HISTORY[: len(HISTORY) - MAX_HISTORY]


def _waktu() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# Aplikasi FastAPI
# ---------------------------------------------------------------------------
app = FastAPI(
    title="SOIL-SENSE AI API",
    description="Smart Penetrometer & Soil Compaction Predictor berbasis Sensor Fusi + Machine Learning",
    version="1.0.0",
)

# CORS: izinkan dashboard & perangkat mengakses API dari mana saja (demo)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok",
        "model": os.path.basename(MODEL_PATH),
        "jumlah_kelas": len(CLASS_ORDER),
        "total_riwayat": len(HISTORY),
        "waktu_server": _waktu(),
    }


@app.get("/api/meta")
def meta() -> dict:
    return {
        "jenis_tanah": JENIS_TANAH_LIST,
        "ambang_kritis_mpa": AMBANG_KRITIS_MPA,
        "kelas": [
            {
                "kelas": k,
                "label": CLASS_LABELS[k],
                "warna": CLASS_COLORS[k],
                "rekomendasi": CLASS_RECOMMENDATIONS[k],
            }
            for k in sorted(CLASS_LABELS)
        ],
    }


@app.post("/api/predict")
def predict(payload: PredictRequest) -> dict:
    jenis = _validasi_jenis(payload.jenis_tanah)
    hasil = _prediksi(payload.kedalaman_cm, payload.kelembapan_persen, payload.resistensi_mpa, jenis)
    hasil["input"] = {
        "kedalaman_cm": payload.kedalaman_cm,
        "kelembapan_persen": payload.kelembapan_persen,
        "resistensi_mpa": payload.resistensi_mpa,
        "jenis_tanah": jenis,
    }
    hasil["timestamp"] = _waktu()

    _catat_riwayat(
        {
            "timestamp": hasil["timestamp"],
            "kedalaman_cm": payload.kedalaman_cm,
            "kelembapan_persen": payload.kelembapan_persen,
            "resistensi_mpa": payload.resistensi_mpa,
            "jenis_tanah": jenis,
            "lat": payload.lat,
            "lng": payload.lng,
            "kelas": hasil["kelas"],
            "label": hasil["label"],
            "warna": hasil["warna"],
            "confidence": hasil["confidence"],
            "penurunan_hasil_persen": hasil["penurunan_hasil_persen"],
            "sumber": payload.sumber or "manual",
        }
    )
    return hasil


@app.post("/api/simulate-probe")
def simulate_probe(payload: ProbeRequest) -> dict:
    """Mensimulasikan penusukan penetrometer dari 0 cm hingga 40 cm (tiap 5 cm)."""
    jenis = _validasi_jenis(payload.jenis_tanah)
    kedalaman_list = list(range(0, 45, 5))  # 0,5,...,40

    profil: List[dict] = []
    for kedalaman in kedalaman_list:
        resistensi = simulate_resistance(
            kedalaman_cm=float(kedalaman),
            kelembapan_persen=payload.kelembapan_persen,
            jenis_tanah=jenis,
            intensitas_plow_pan=payload.intensitas_pemadatan,
        )
        hasil = _prediksi(kedalaman, payload.kelembapan_persen, resistensi, jenis)
        titik = {
            "kedalaman_cm": kedalaman,
            "resistensi_mpa": round(resistensi, 3),
            "kelas": hasil["kelas"],
            "label": hasil["label"],
            "warna": hasil["warna"],
            "confidence": hasil["confidence"],
            "penurunan_hasil_persen": hasil["penurunan_hasil_persen"],
            "rekomendasi": hasil["rekomendasi"],
        }
        profil.append(titik)

        _catat_riwayat(
            {
                "timestamp": _waktu(),
                "kedalaman_cm": kedalaman,
                "kelembapan_persen": payload.kelembapan_persen,
                "resistensi_mpa": titik["resistensi_mpa"],
                "jenis_tanah": jenis,
                "lat": payload.lat,
                "lng": payload.lng,
                "kelas": hasil["kelas"],
                "label": hasil["label"],
                "warna": hasil["warna"],
                "confidence": hasil["confidence"],
                "penurunan_hasil_persen": hasil["penurunan_hasil_persen"],
                "sumber": "simulasi",
            }
        )

    # Titik dengan resistensi tertinggi dianggap lokasi hardpan terdeteksi
    terdalam = max(profil, key=lambda t: t["resistensi_mpa"])
    kelas_dominan = max(
        range(3), key=lambda k: sum(1 for t in profil if t["kelas"] == k)
    )
    avg_resistensi = float(np.mean([t["resistensi_mpa"] for t in profil]))

    return {
        "kedalaman_hardpan_cm": terdalam["kedalaman_cm"],
        "resistensi_puncak_mpa": terdalam["resistensi_mpa"],
        "rata_rata_resistensi_mpa": round(avg_resistensi, 3),
        "status_dominan": CLASS_LABELS[kelas_dominan],
        "warna_dominan": CLASS_COLORS[kelas_dominan],
        "rekomendasi": CLASS_RECOMMENDATIONS[kelas_dominan],
        "jenis_tanah": jenis,
        "kelembapan_persen": payload.kelembapan_persen,
        "profil": profil,
    }


@app.get("/api/history")
def history(limit: int = 200) -> dict:
    data = HISTORY[-limit:] if limit > 0 else HISTORY
    return {"total": len(HISTORY), "data": list(reversed(data))}


@app.get("/api/stats")
def stats() -> dict:
    if not HISTORY:
        return {
            "rata_rata_resistensi_mpa": 0.0,
            "kedalaman_hardpan_cm": None,
            "indeks_kesehatan": 0.0,
            "status_dominan": "-",
            "warna_dominan": "#94a3b8",
            "total_pengukuran": 0,
        }

    resistensi = [r["resistensi_mpa"] for r in HISTORY]
    hardpan = [r["kedalaman_cm"] for r in HISTORY if r["kelas"] == 2]
    indeks = float(np.mean([health_index(r["kelas"]) for r in HISTORY]))
    kelas_dominan = max(range(3), key=lambda k: sum(1 for r in HISTORY if r["kelas"] == k))

    return {
        "rata_rata_resistensi_mpa": round(float(np.mean(resistensi)), 3),
        "kedalaman_hardpan_cm": round(float(np.mean(hardpan)), 1) if hardpan else None,
        "indeks_kesehatan": round(indeks, 1),
        "status_dominan": CLASS_LABELS[kelas_dominan],
        "warna_dominan": CLASS_COLORS[kelas_dominan],
        "total_pengukuran": len(HISTORY),
    }


@app.get("/api/soil-context")
def soil_context(lat: float, lng: float) -> dict:
    """Konteks lingkungan titik ukur dari data terbuka (Open-Meteo + ISRIC SoilGrids).

    Gratis dan tanpa API key. Sumber SoilGrids bersifat best-effort: bila layanannya
    sedang tumbang, kolom tekstur dikembalikan dengan tersedia=False.
    """
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lng <= 180.0):
        raise HTTPException(status_code=422, detail="Koordinat tidak valid.")
    return konteks_lahan(lat, lng)


# ---------------------------------------------------------------------------
# Seeding 15 data dummy awal (titik lahan pertanian Indonesia)
# ---------------------------------------------------------------------------
def _seed_history() -> None:
    lokasi = [
        ("Lembang, Bandung", -6.8117, 107.6175, "Lempung", 22.0, 0.9),
        ("Sleman, Yogyakarta", -7.7153, 110.3554, "Lempung", 28.0, 2.1),
        ("Malang, Jawa Timur", -7.9666, 112.6326, "Liat", 26.0, 2.3),
        ("Ciwidey, Bandung", -7.1167, 107.5000, "Berpasir", 20.0, 0.4),
        ("Bogor, Jawa Barat", -6.5972, 106.7956, "Liat", 30.0, 1.4),
        ("Subang, Jawa Barat", -6.5714, 107.7583, "Berpasir", 25.0, 1.2),
        ("Jember, Jawa Timur", -8.1689, 113.7020, "Lempung", 24.0, 1.8),
        ("Brebes, Jawa Tengah", -6.8720, 109.0433, "Liat", 27.0, 2.0),
        ("Karawang, Jawa Barat", -6.3053, 107.3066, "Lempung", 23.0, 1.6),
        ("Deli Serdang, Sumut", 3.5849, 98.6763, "Berpasir", 18.0, 0.6),
        ("Solok, Sumatera Barat", -0.7893, 100.6543, "Liat", 29.0, 2.2),
        ("Lampung Tengah", -4.9000, 105.2500, "Lempung", 22.5, 1.1),
        ("Bone, Sulawesi Selatan", -4.5386, 120.3297, "Liat", 31.0, 1.9),
        ("Kediri, Jawa Timur", -7.8480, 112.0178, "Berpasir", 19.0, 0.5),
        ("Tabalong, Kalimantan Selatan", -2.2000, 115.4000, "Lempung", 25.5, 1.5),
    ]

    rng = np.random.default_rng(2026)
    sekarang = dt.datetime.now()
    for i, (nama, lat, lng, jenis, kedalaman, intensitas) in enumerate(lokasi):
        kelembapan = float(rng.uniform(18.0, 38.0))
        resistensi = simulate_resistance(kedalaman, kelembapan, jenis, intensitas)
        hasil = _prediksi(kedalaman, kelembapan, resistensi, jenis)
        _catat_riwayat(
            {
                "timestamp": (sekarang - dt.timedelta(hours=len(lokasi) - i)).isoformat(timespec="seconds"),
                "lokasi": nama,
                "kedalaman_cm": kedalaman,
                "kelembapan_persen": round(kelembapan, 1),
                "resistensi_mpa": round(resistensi, 3),
                "jenis_tanah": jenis,
                "lat": lat,
                "lng": lng,
                "kelas": hasil["kelas"],
                "label": hasil["label"],
                "warna": hasil["warna"],
                "confidence": hasil["confidence"],
                "penurunan_hasil_persen": hasil["penurunan_hasil_persen"],
                "sumber": "dummy",
            }
        )


_seed_history()


# ---------------------------------------------------------------------------
# Sajikan dashboard frontend pada root URL (harus didaftarkan PALING AKHIR)
# ---------------------------------------------------------------------------
if os.path.isdir(FRONTEND_DIR):
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
