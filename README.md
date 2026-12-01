# 🌱 SOIL-SENSE AI

**Smart Penetrometer & Soil Compaction Predictor berbasis Sensor Fusi + Machine Learning**

Sistem monitoring & prediksi pemadatan tanah (*soil compaction*) untuk mendukung tema
**Lomba Esai World Soil Day 2026 — _"Tackle Soil Compaction, Boost Food Production"_ **.

SOIL-SENSE AI menggabungkan **sensor fusi** (load cell, ultrasonik/ToF, kelembapan kapasitif) pada
perangkat ESP32 dengan **model Machine Learning (RandomForest)** yang berjalan di backend FastAPI,
lalu menyajikannya dalam **dashboard web interaktif** (grafik profil tanah, korelasi, peta spasial,
dan riwayat pengukuran).

---

## 📁 Struktur Proyek

```
Soil/
├── backend/
│   ├── soil_physics.py              # Logika fisika tanah (dipakai bersama training & API)
│   ├── train_model.py               # Generator dataset sintetis + pelatihan RandomForest
│   ├── main.py                      # REST API FastAPI (+ menyajikan dashboard)
│   ├── requirements.txt             # Dependensi Python
│   └── soil_compaction_model.pkl    # Model hasil training (dibuat otomatis)
├── frontend/
│   └── index.html                   # Dashboard (Tailwind CDN + Chart.js + Leaflet.js)
├── firmware/
│   └── soil_sense_esp32.ino         # Firmware ESP32 (Arduino C++)
└── README.md
```

---

## ⚙️ Kelas Pemadatan Tanah

| Kelas | Label | Rekomendasi Agronomi |
|:---:|---|---|
| **0** | Gembur (Optimal) | Pertahankan pola tanam & olah tanah minimum. |
| **1** | Kompaksi Sedang | Terapkan Bio-tillage / tanaman penutup tanah berakar dalam (Cover Crop). |
| **2** | Kompaksi Kritis (Hardpan) | Lakukan pembajakan dalam presisi (Subsoiling) pada kedalaman terdeteksi. |

**Fitur input model:** `kedalaman_cm` (5–45), `kelembapan_persen` (10–45), `resistensi_mpa` (0.3–5.0),
`jenis_tanah` (Lempung / Liat / Berpasir).

**Logika fisika tanah** yang ditanamkan pada dataset sintetis ([soil_physics.py](backend/soil_physics.py)):
- Lapisan bajak (*plow pan / hardpan*) dimodelkan sebagai kurva Gaussian dengan puncak di **22,5 cm** (rentang 15–30 cm).
- Kadar air memengaruhi pembacaan: tanah **kering → resistensi naik**, tanah **lembap → lebih lunak**.
- Resistensi naik seiring bertambahnya kedalaman (efek beban/*overburden*).

---

## 🚀 Cara Menjalankan (Backend + Dashboard)

> Prasyarat: **Python 3.10+**

```powershell
# 1) Masuk ke folder backend
cd backend

# 2) (Disarankan) buat virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3) Install dependensi
pip install -r requirements.txt

# 4) Latih model (membuat soil_compaction_model.pkl + menampilkan metrik)
python train_model.py

# 5) Jalankan server FastAPI
python -m uvicorn main:app --host 0.0.0.0 --port 8000
```

Buka browser: **http://localhost:8000**

Dashboard akan langsung terisi otomatis (15 data dummy awal di lahan pertanian Indonesia,
grafik, dan peta), lalu menjalankan **simulasi penusukan 0–40 cm** saat halaman dibuka.

Dokumentasi API interaktif (Swagger): **http://localhost:8000/docs**

---

## 🧠 Melatih Ulang Model

```powershell
cd backend
python train_model.py
```

Output di terminal mencakup: distribusi kelas, **akurasi uji**, *classification report*,
*confusion matrix*, dan *feature importance*. Hasil terakhir (referensi):

- Akurasi uji ≈ **93,5 %**
- Fitur paling berpengaruh: `resistensi_mpa` (≈64 %), diikuti `kedalaman_cm` dan `jenis_tanah`.

Ingin menambah data nyata? Ganti fungsi `generate_dataset()` di [train_model.py](backend/train_model.py)
dengan pembacaan dari CSV/ESP32, lalu latih ulang.

---

## 🔌 REST API

| Method | Endpoint | Deskripsi |
|---|---|---|
| `GET` | `/api/health` | Status server & model. |
| `GET` | `/api/meta` | Metadata kelas, ambang kritis, jenis tanah. |
| `POST` | `/api/predict` | Prediksi 1 titik ukur sensor. |
| `POST` | `/api/simulate-probe` | Simulasi penusukan penetrometer 0–40 cm (tiap 5 cm). |
| `GET` | `/api/history` | Riwayat pengukuran (terisi 15 data dummy awal). |
| `GET` | `/api/stats` | Ringkasan KPI (rata-rata resistensi, hardpan, indeks kesehatan, status dominan). |

### Contoh `POST /api/predict`

```json
{
  "kedalaman_cm": 25,
  "kelembapan_persen": 28,
  "resistensi_mpa": 3.2,
  "jenis_tanah": "Liat",
  "lat": -6.8117,
  "lng": 107.6175,
  "sumber": "manual"
}
```

Respons (contoh):

```json
{
  "kelas": 2,
  "label": "Kompaksi Kritis (Hardpan)",
  "warna": "#ef4444",
  "confidence": 99.12,
  "penurunan_hasil_persen": 39.2,
  "indeks_kesehatan": 20.0,
  "rekomendasi": "Lakukan pembajakan dalam presisi (Subsoiling) pada kedalaman terdeteksi.",
  "probabilitas": { "Gembur (Optimal)": 0.4, "Kompaksi Sedang": 0.5, "Kompaksi Kritis (Hardpan)": 99.1 }
}
```

### Contoh `POST /api/simulate-probe`

```json
{ "kelembapan_persen": 30, "jenis_tanah": "Liat", "intensitas_pemadatan": 2.0 }
```

Mengembalikan `profil` berisi 9 titik (0, 5, … 40 cm) beserta kelas & rekomendasinya,
plus ringkasan `kedalaman_hardpan_cm`, `resistensi_puncak_mpa`, dan `status_dominan`.

---

## 📡 Menghubungkan Perangkat ESP32

1. **Rakit rangkaian** sesuai catatan wiring di bagian atas
   [soil_sense_esp32.ino](firmware/soil_sense_esp32.ino):
   - Load Cell + HX711 → GPIO 32 (DOUT) & 33 (SCK)
   - HC-SR04 → GPIO 5 (TRIG) & 18 (ECHO)
   - Kelembapan kapasitif → GPIO 34 (ADC)
2. **Install library** di Arduino IDE: `HX711 Arduino Library` (bogde) & `ArduinoJson`.
3. **Sesuaikan konfigurasi** di bagian atas firmware:
   - `WIFI_SSID` / `WIFI_PASSWORD`
   - `SERVER_URL` → `http://<IP-LAN-komputer>:8000/api/predict`
     (cari IP dengan `ipconfig`; pastikan ESP32 & komputer berada di jaringan Wi-Fi yang sama)
   - `LOADCELL_CALIBRATION` (hasil kalibrasi load cell)
4. **Upload** ke ESP32 dan buka **Serial Monitor (115200 baud)**.
5. Saat penetrometer menusuk tanah (kedalaman > 1 cm), ESP32 otomatis mengirim JSON ke
   `/api/predict` dan titik baru langsung muncul di dashboard.

> **Konversi resistensi:** luas kerucut 1,29 cm² → `P(MPa) = F(Newton) / 129`.

---

## 🖥️ Fitur Dashboard

- **4 Kartu KPI**: Rata-rata Resistensi (MPa), Kedalaman Hardpan (cm), Indeks Kesehatan Tanah (%), Status Lahan Dominan.
- **Simulator Sensor**: slider kedalaman, kelembapan, resistensi + dropdown jenis tanah → tombol **"Analisis dengan AI"**.
- **Simulasi Penusukan (0–40 cm)**: animasi profil tanah secara bertahap (real-time).
- **Grafik 1** — Profil Vertikal Pemadatan Tanah (resisteansi vs kedalaman terbalik, garis batas kritis 2,0 MPa).
- **Grafik 2** — Korelasi Kelembapan vs Resistensi Penetrasi (scatter per kelas).
- **Peta Spasial** (Leaflet.js) — marker berwarna hijau/kuning/merah sesuai tingkat kompaksi + popup detail.
- **Tabel Riwayat** dengan tombol **Export CSV**.

**Tips:** klik pada peta untuk memilih titik koordinat lahan sebelum menekan "Analisis dengan AI".

---

## 🛠️ Troubleshooting

| Masalah | Solusi |
|---|---|
| `Model 'soil_compaction_model.pkl' tidak ditemukan` | Jalankan dulu `python train_model.py`. |
| Dashboard kosong / "Server Offline" | Pastikan server `uvicorn` berjalan dan dibuka via `http://localhost:8000`. |
| ESP32 gagal kirim data | Cek `SERVER_URL` (IP LAN benar), Wi-Fi 2,4 GHz, dan firewall komputer. |
| Nilai resistensi tidak wajar | Lakukan kalibrasi ulang `LOADCELL_CALIBRATION`. |

---

## ⚠️ Disclaimer

Dataset yang digunakan adalah **data sintetis** yang dibangkitkan dari model fisika tanah untuk
keperluan demonstrasi/kompetisi. Hasil prediksi pada lahan sesungguhnya memerlukan **kalibrasi
perangkat** dan **validasi data lapangan**.

---

<div align="center">
<b>SOIL-SENSE AI</b> — Tackle Soil Compaction, Boost Food Production 🌾<br/>
Lomba Esai World Soil Day 2026
</div>
