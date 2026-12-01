"""
SOIL-SENSE AI — Konteks lahan dari data terbuka (gratis, tanpa API key)
=======================================================================
Menggabungkan dua sumber:

1. Open-Meteo     (https://api.open-meteo.com)
   Cuaca terkini, suhu tanah, dan kelembapan tanah pada beberapa kedalaman.
   Stabil, tanpa API key, tanpa batas ketat.

2. ISRIC SoilGrids (https://rest.isric.org)
   Tekstur tanah (liat/pasir/debu), bulk density, karbon organik, dan pH.
   CATATAN: layanan ini masih tahap BETA sehingga dapat sewaktu-waktu gagal
   (fair-use 5 permintaan/menit, downtime tidak dijamin). Karena itu modul ini
   menanganinya secara best-effort: bila gagal, konteks tetap dikembalikan
   dengan flag tersedia=False agar dashboard tidak ikut rusak.

Semua permintaan diberi cache TTL untuk menghemat kuota layanan.
"""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request

TIMEOUT_DETIK = 8.0
CACHE_TTL_DETIK = 600.0
_USER_AGENT = "SoilSenseAI/1.0 (proyek edukasi World Soil Day 2026)"

_CACHE: dict = {}

_OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
_SOILGRIDS_URL = "https://rest.isric.org/soilgrids/v2.0/properties/query"

# Kedalaman profil kelembapan tanah dari model Open-Meteo
_LAPISAN_KELEMBAPAN = [
    ("0–1 cm", "soil_moisture_0_to_1cm"),
    ("3–9 cm", "soil_moisture_3_to_9cm"),
    ("9–27 cm", "soil_moisture_9_to_27cm"),
]

# Properti SoilGrids yang diambil (0-5 cm dan 15-30 cm, relevan dengan plow pan)
_PROPERTI_SOILGRIDS = ["clay", "sand", "silt", "bdod", "soc", "phh2o"]
_KEDALAMAN_SOILGRIDS = ["0-5cm", "15-30cm"]

# Kode cuaca WMO -> deskripsi Bahasa Indonesia
_KONDISI_CUACA = {
    0: "Cerah", 1: "Cerah berawan", 2: "Berawan sebagian", 3: "Mendung",
    45: "Berkabut", 48: "Kabut beku",
    51: "Gerimis ringan", 53: "Gerimis sedang", 55: "Gerimis lebat",
    56: "Gerimis beku ringan", 57: "Gerimis beku lebat",
    61: "Hujan ringan", 63: "Hujan sedang", 65: "Hujan lebat",
    66: "Hujan beku ringan", 67: "Hujan beku lebat",
    71: "Salju ringan", 73: "Salju sedang", 75: "Salju lebat", 77: "Butiran salju",
    80: "Hujan lokal ringan", 81: "Hujan lokal sedang", 82: "Hujan lokal lebat",
    85: "Hujan salju lokal ringan", 86: "Hujan salju lokal lebat",
    95: "Badai petir", 96: "Badai petir + hujan es", 99: "Badai petir hebat + hujan es",
}


def _get_json(url: str) -> dict:
    """Ambil JSON dari URL dengan User-Agent yang sopan."""
    req = urllib.request.Request(
        url, headers={"User-Agent": _USER_AGENT, "Accept": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=TIMEOUT_DETIK) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _dengan_cache(kunci: str, pembuat):
    """Cache sederhana berbasis TTL agar hemat kuota (ISRIC fair-use 5/menit)."""
    sekarang = time.time()
    tersimpan = _CACHE.get(kunci)
    if tersimpan and sekarang - tersimpan[0] < CACHE_TTL_DETIK:
        return tersimpan[1]
    nilai = pembuat()
    _CACHE[kunci] = (sekarang, nilai)
    return nilai


# ---------------------------------------------------------------------------
# Sumber 1 — Open-Meteo
# ---------------------------------------------------------------------------
def _open_meteo(lat: float, lng: float) -> dict:
    params = {
        "latitude": lat,
        "longitude": lng,
        "current": "temperature_2m,relative_humidity_2m,precipitation,weather_code,soil_temperature_0cm",
        "hourly": "soil_moisture_0_to_1cm,soil_moisture_3_to_9cm,soil_moisture_9_to_27cm",
        "timezone": "auto",
        "forecast_days": 1,
    }
    payload = _get_json(_OPEN_METEO_URL + "?" + urllib.parse.urlencode(params))

    current = payload.get("current") or {}
    hourly = payload.get("hourly") or {}
    waktu = list(hourly.get("time") or [])
    jam_ini = current.get("time")
    idx = waktu.index(jam_ini) if jam_ini in waktu else 0

    def kelembapan(kunci: str):
        deret = hourly.get(kunci) or []
        if idx >= len(deret) or deret[idx] is None:
            return None
        # Open-Meteo memakai m3/m3 -> konversi ke % volume
        return round(float(deret[idx]) * 100.0, 1)

    lapisan = []
    for label, kunci in _LAPISAN_KELEMBAPAN:
        nilai = kelembapan(kunci)
        if nilai is not None:
            lapisan.append({"label": label, "kelembapan_persen": nilai})

    rerata = (
        round(sum(x["kelembapan_persen"] for x in lapisan) / len(lapisan), 1)
        if lapisan else None
    )
    kode = current.get("weather_code")

    return {
        "tersedia": True,
        "waktu": current.get("time"),
        "zona_waktu": payload.get("timezone"),
        "elevasi_m": payload.get("elevation"),
        "suhu_udara_c": current.get("temperature_2m"),
        "kelembapan_udara_persen": current.get("relative_humidity_2m"),
        "presipitasi_mm": current.get("precipitation"),
        "suhu_tanah_c": current.get("soil_temperature_0cm"),
        "kode_cuaca": kode,
        "kondisi": _KONDISI_CUACA.get(kode, "Tidak diketahui"),
        "lapisan_kelembapan": lapisan,
        "kelembapan_tanah_rerata_persen": rerata,
        "sumber": "Open-Meteo",
    }


# ---------------------------------------------------------------------------
# Sumber 2 — ISRIC SoilGrids (best-effort)
# ---------------------------------------------------------------------------
def _soilgrids(lat: float, lng: float) -> dict:
    query = [("lon", lng), ("lat", lat)]
    query += [("property", p) for p in _PROPERTI_SOILGRIDS]
    query += [("depth", d) for d in _KEDALAMAN_SOILGRIDS]
    query += [("value", "mean")]
    payload = _get_json(_SOILGRIDS_URL + "?" + urllib.parse.urlencode(query))

    kumpulan: dict = {}
    for layer in (payload.get("properties") or {}).get("layers") or []:
        nama = layer.get("name")
        unit = layer.get("unit_measure") or {}
        faktor = float(unit.get("d_factor") or 1) or 1.0
        for kedalaman in layer.get("depths") or []:
            label = kedalaman.get("label")
            nilai = (kedalaman.get("values") or {}).get("mean")
            if label is None or nilai is None:
                continue
            kumpulan.setdefault(label, {})[nama] = round(float(nilai) / faktor, 2)

    if not kumpulan:
        raise ValueError("SoilGrids tidak mengembalikan data untuk titik ini")

    urut = [label for label in _KEDALAMAN_SOILGRIDS if label in kumpulan]
    lapisan = [{"label": label, **kumpulan[label]} for label in urut]

    # Estimasi jenis tanah dari fraksi lapisan atas (segitiga USDA disederhanakan)
    atas = kumpulan.get(_KEDALAMAN_SOILGRIDS[0], {})
    liat, pasir = atas.get("clay"), atas.get("sand")
    jenis = None
    if liat is not None and pasir is not None:
        if liat >= 35:
            jenis = "Liat"
        elif pasir >= 60:
            jenis = "Berpasir"
        else:
            jenis = "Lempung"

    return {
        "tersedia": True,
        "lapisan": lapisan,
        "jenis_tanah_estimasi": jenis,
        "sumber": "ISRIC SoilGrids v2.0",
    }


# ---------------------------------------------------------------------------
# API publik modul
# ---------------------------------------------------------------------------
def konteks_lahan(lat: float, lng: float) -> dict:
    """Gabungan konteks iklim + tanah untuk satu titik koordinat."""
    hasil = {"koordinat": {"lat": lat, "lng": lng}}

    kunci_cuaca = f"om:{lat:.4f},{lng:.4f}"
    try:
        hasil["cuaca"] = _dengan_cache(kunci_cuaca, lambda: _open_meteo(lat, lng))
    except Exception as exc:  # noqa: BLE001 - apa pun penyebabnya, jangan gagalkan endpoint
        hasil["cuaca"] = {
            "tersedia": False,
            "pesan": f"Open-Meteo tidak dapat diakses saat ini ({type(exc).__name__}).",
            "sumber": "Open-Meteo",
        }

    kunci_tekstur = f"sg:{lat:.4f},{lng:.4f}"
    try:
        hasil["tekstur"] = _dengan_cache(kunci_tekstur, lambda: _soilgrids(lat, lng))
    except Exception:  # noqa: BLE001
        hasil["tekstur"] = {
            "tersedia": False,
            "pesan": "Layanan SoilGrids (ISRIC) sedang tidak dapat diakses. Data ini bersifat best-effort karena layanannya masih beta.",
            "sumber": "ISRIC SoilGrids v2.0",
        }

    return hasil
