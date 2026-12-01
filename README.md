# SOIL-SENSE AI: Smart Penetrometer & Soil Compaction Predictor

![Python](https://img.shields.io/badge/Python-3.10+-3776AB.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-RandomForest-F7931E.svg)
![ESP32](https://img.shields.io/badge/ESP32-Sensor%20Fusion-E7352C.svg)
![Domain](https://img.shields.io/badge/Domain-Soil%20Science%20%26%20Agriculture-22C55E.svg)
![License](https://img.shields.io/badge/License-MIT-License-lightgrey.svg)

A decoupled soil compaction monitoring platform built for the **World Soil Day 2026 Essay Competition** (*"Tackle Soil Compaction, Boost Food Production"*). A **FastAPI + scikit-learn** backend classifies soil compaction into three agronomic classes from sensor-fusion readings, while a single-file **Tailwind + Chart.js + Leaflet** dashboard renders the vertical soil profile, moisture–resistance correlation, spatial map, and measurement history. A **firmware** sketch for an ESP32 penetrometer (load cell, ultrasonic depth, capacitive moisture) streams live readings into the same API.

---

## 📌 Technical Highlights

- 🔬 **Sensor Fusion on ESP32**: An **HX711 24-bit ADC** reads a **4-wire S-Type load cell (50 kg / ~490 N)** for penetration force, an **HC-SR04 ultrasonic sensor** measures penetration depth, and a **capacitive soil-moisture sensor** captures water content — all fused on a single microcontroller and POSTed as JSON to the API.
- 🧠 **Physics-Informed ML**: A **RandomForestClassifier** (300 trees, `max_depth=14`, `class_weight="balanced"`, `random_state=42`) trained on a synthetic dataset generated from a soil-physics simulator, so the three output classes (*Gembur / Kompaksi Sedang / Kompaksi Kritis*) follow real agronomic behaviour rather than arbitrary rules.
- 🪨 **Plow-Pan (Hardpan) Modeling**: The compacted tillage layer is modeled as a **Gaussian** peaked at **22.5 cm** over the **15–30 cm** horizon ($\sigma = 5.0$), reproducing the characteristic resistance spike agronomists sample for.
- 💧 **Moisture & Depth Response**: `moisture_factor = 1.30 − 0.60·(m − 10)/35` (drier soil reads harder) and `depth_factor = 1 + 0.010·max(0, d − 10)` (overburden effect), clamped to a **0.3–5.0 MPa** physical envelope.
- ⚙️ **Cone Conversion**: Penetration resistance is derived from force via the standard 1.29 cm² cone area:
  $$P\ (\text{MPa}) = \frac{F\ (\text{N})}{129}$$
- 🌐 **Free Open Data, No API Key**: Field context blends **Open-Meteo** (air/soil temperature, humidity, multi-depth soil moisture) with **ISRIC SoilGrids v2.0** (clay/sand/silt, bulk density, organic carbon, pH → estimated soil type), cached for 600 s and handled best-effort so a SoilGrids outage never breaks the dashboard.
- 🧪 **Live Penetration Simulation**: `/api/simulate-probe` walks the profile from **0 → 40 cm in 5 cm steps** through the physics model, returning a full per-depth profile, the detected hardpan depth, peak resistance, and a dominant status — no physical tool required for a demo.
- ⚙️ **100% Decoupled Architecture**: The dashboard and firmware talk to the backend purely over REST, and the FastAPI app also serves the static frontend at `/`, so the whole system runs from a single `uvicorn` process.

---

## 📈 Performance Characteristics

RandomForest evaluation on a **200-sample held-out test set** (80/20 stratified split of the 1,000-sample synthetic dataset):

| Class | Precision | Recall | F1-score | Support |
| --- | --- | --- | --- | --- |
| Gembur (Optimal) | 0.960 | 0.980 | 0.970 | 99 |
| Kompaksi Sedang | 0.946 | 0.886 | 0.915 | 79 |
| Kompaksi Kritis (Hardpan) | 0.800 | 0.909 | 0.851 | 22 |
| **Accuracy** | — | — | **0.935** | 200 |
| **Macro avg** | 0.902 | 0.925 | 0.912 | 200 |
| **Weighted avg** | 0.937 | 0.935 | 0.935 | 200 |

*Overall test accuracy is 93.5 %. The critical (hardpan) class has the smallest support (22 samples) yet remains the highest-stakes prediction — recall of 0.909 keeps false negatives on real hardpan low.*

**Feature importance** (Gini, from the trained pipeline):

| Feature | Importance |
| --- | --- |
| `resistensi_mpa` | 64.0 % |
| `kedalaman_cm` | 9.6 % |
| `jenis_tanah=Berpasir` | 8.1 % |
| `jenis_tanah=Liat` | 8.0 % |
| `kelembapan_persen` | 7.7 % |
| `jenis_tanah=Lempung` | 2.7 % |

Penetration resistance alone drives two-thirds of the decision — consistent with the physics, since it is the primary penetrometer signal.

---

## 🛠️ Usage

1. Clone the repository:
   ```bash
   git clone https://github.com/faridpangestu06081965/SOIL-SENSE_AI.git
   cd SOIL-SENSE_AI
   ```
2. Set up the backend and train the model:
   ```bash
   cd backend
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1        # Windows (bash: source .venv/bin/activate)
   pip install -r requirements.txt
   python train_model.py               # generates soil_compaction_model.pkl + prints metrics
   ```
3. Start the API + dashboard:
   ```bash
   python -m uvicorn main:app --reload --host 0.0.0.0 --port 8000
   ```
   * Dashboard: `http://localhost:8000`
   * Interactive API docs (Swagger): `http://localhost:8000/docs`

   The dashboard seeds itself with **15 dummy Indonesian farm plots** and runs a **0–40 cm penetration simulation** on first load.

4. *(Optional)* Flash the ESP32 firmware — open [soil_sense_esp32.ino](firmware/soil_sense_esp32.ino) in Arduino IDE, install the **HX711** (bogde) & **ArduinoJson** libraries, set `WIFI_SSID` / `WIFI_PASSWORD` / `SERVER_URL` (`http://<LAN-IP>:8000/api/predict`) / `LOADCELL_CALIBRATION`, then upload and open the Serial Monitor at **115200 baud**.

---

## 🧩 Models

| Key | Label | Type |
| --- | --- | --- |
| `random_forest` | Random Forest | `RandomForestClassifier` — 300 trees, `max_depth=14`, `class_weight="balanced"` |

The pipeline is `ColumnTransformer` (numeric `passthrough` + `OneHotEncoder(handle_unknown="ignore")` for `jenis_tanah`) → `RandomForestClassifier`, saved with **joblib** as `soil_compaction_model.pkl`.

Output classes:

| Class | Label | Colour | Agronomic Recommendation |
| :---: | --- | --- | --- |
| `0` | Gembur (Optimal) | `#10b981` | Pertahankan pola tanam & olah tanah minimum. |
| `1` | Kompaksi Sedang | `#f59e0b` | Terapkan bio-tillage / cover crop berakar dalam. |
| `2` | Kompaksi Kritis (Hardpan) | `#ef4444` | Lakukan subsoiling presisi pada kedalaman terdeteksi. |

The **2.0 MPa** threshold marks critical compaction; classes 0/1/2 are separated in the physics model at **1.6 MPa** and **2.8 MPa** respectively.

---

## 📊 Dataset

The dataset is **synthetic**, generated in [train_model.py](backend/train_model.py) from the physics simulator in [soil_physics.py](backend/soil_physics.py) — there is no external download.

| Property | Value |
| --- | --- |
| Generator | Physics simulator (plow-pan Gaussian + moisture/depth factors) |
| Samples | 1,000 (`random_state=42`) |
| Features | `kedalaman_cm`, `kelembapan_persen`, `resistensi_mpa`, `jenis_tanah` |
| Soil types | Lempung, Liat, Berpasir |
| Classes | 3 — Gembur / Kompaksi Sedang / Kompaksi Kritis |
| Class distribution | 494 / 394 / 112 |
| Split | 800 train / 200 test (80/20, stratified) |
| Value ranges | depth 0–60 cm · moisture 0–100 % · resistance 0–10 MPa |

To use real data, replace `generate_dataset()` with readings loaded from CSV or the ESP32 stream, then retrain.

---

## 📡 API Reference

Base URL: `http://127.0.0.1:8000`

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/api/health` | Service status, model name, class count, history size |
| `GET` | `/api/meta` | Class metadata, critical threshold, soil types |
| `POST` | `/api/predict` | Predict compaction class for a single sensor reading |
| `POST` | `/api/simulate-probe` | Simulate a penetrometer push from 0–40 cm (5 cm steps) |
| `GET` | `/api/history` | Measurement history (seeded with 15 dummy plots) |
| `GET` | `/api/stats` | Dashboard KPIs (mean resistance, hardpan depth, health index, dominant status) |
| `GET` | `/api/soil-context` | Field climate + soil context from Open-Meteo & SoilGrids |
| `GET` | `/` | Dashboard (static frontend) |

### `POST /api/predict`

| Field | Type | Default | Notes |
| --- | --- | --- | --- |
| `kedalaman_cm` | float | required | 0–60 |
| `kelembapan_persen` | float | required | 0–100 |
| `resistensi_mpa` | float | required | 0–10 |
| `jenis_tanah` | string | `Lempung` | `Lempung` / `Liat` / `Berpasir` |
| `lat`, `lng` | float | `null` | Optional plot coordinates |
| `sumber` | string | `manual` | `manual` / `esp32` / `simulasi` |

The response contains `kelas`, `label`, `warna`, `confidence`, `penurunan_hasil_persen`, `indeks_kesehatan`, `rekomendasi`, `probabilitas`, `input`, and `timestamp`.

### `POST /api/simulate-probe`

| Field | Type | Default | Notes |
| --- | --- | --- | --- |
| `kelembapan_persen` | float | `25.0` | 0–100 |
| `jenis_tanah` | string | `Lempung` | Soil type |
| `intensitas_pemadatan` | float | `1.4` | 0.0–2.5 (plow-pan strength in MPa) |
| `lat`, `lng` | float | `null` | Optional plot coordinates |

Returns `kedalaman_hardpan_cm`, `resistensi_puncak_mpa`, `rata_rata_resistensi_mpa`, `status_dominan`, `warna_dominan`, `rekomendasi`, and a `profil` array of 9 depth points (0, 5, … 40 cm).

### `GET /api/soil-context`

| Query param | Type | Default | Notes |
| --- | --- | --- | --- |
| `lat` | float | required | −90 to 90 |
| `lng` | float | required | −180 to 180 |

Returns weather, soil temperature, multi-depth soil moisture (Open-Meteo) and texture/pH/BDOD/SOC (SoilGrids). Results are cached 600 s; if SoilGrids is down the texture block returns with `tersedia=false` rather than failing.

---

## 🗂️ Project Structure

```
Soil/
├── backend/                          # FastAPI service (Python)
│   ├── main.py                       # REST API + dashboard mount + history seeding
│   ├── soil_physics.py               # Shared soil-physics & class definitions
│   ├── train_model.py                # Synthetic dataset generator + RandomForest training
│   ├── soil_context.py               # Open-Meteo + ISRIC SoilGrids client (cached)
│   ├── requirements.txt              # Python dependencies
│   └── soil_compaction_model.pkl     # Trained model (joblib)
├── frontend/                         # Dashboard (single-file, CDN)
│   └── index.html                    # Tailwind + Chart.js + Leaflet
├── firmware/
│   └── soil_sense_esp32.ino          # ESP32 sensor-fusion firmware (Arduino C++)
├── wiring_diagram.svg                # Schematic wiring diagram (vector)
├── wiring_diagram.png                # Schematic wiring diagram (raster, @2×)
└── README.md
```

---

## ⚠️ Error Handling

| Status | When |
| --- | --- |
| `422` | `jenis_tanah` is not one of `Lempung` / `Liat` / `Berpasir`, or `lat`/`lng` are out of range |
| `200` | `/api/soil-context` succeeds but SoilGrids is down — texture returned with `tersedia=false` |
| Startup error | `soil_compaction_model.pkl` missing → `RuntimeError` on boot (`python train_model.py` first) |

The dashboard degrades gracefully: a SoilGrids outage, an empty history, or a missing optional coordinate never breaks the page.

---

## 📝 Notes

- **Synthetic data disclaimer**: The training dataset and the initial 15-plot history are **generated from a physics model** for demonstration and competition purposes. Real-field predictions require device calibration and field validation.
- **Hardware pin map** (matches [wiring_diagram.svg](wiring_diagram.svg)): HX711 `DOUT → GPIO 32`, `SCK → GPIO 33`; HC-SR04 `TRIG → GPIO 5`, `ECHO → GPIO 18` (via **R1 1kΩ / R2 2kΩ voltage divider**); capacitive moisture `AOUT → GPIO 34` (ADC1, input-only). The HC-SR04 echo pin is 5 V and **must** use the divider before reaching the 3.3 V GPIO.
- **Model artifact**: `soil_compaction_model.pkl` ships with the repository, so the API boots without retraining. Regenerate or refresh it any time with `python train_model.py`.
- **Credentials**: `.env`, `secrets.*`, `wifi_credentials.*`, virtualenvs, and `__pycache__/` are excluded via [.gitignore](.gitignore) — never commit real Wi-Fi keys or tokens.
- **Operational assumptions**: critical threshold **2.0 MPa**, cone area **1.29 cm²** (`P = F/129`), plow-pan peak **22.5 cm**, history cap **500 records**.

---

<div align="center">
<b>SOIL-SENSE AI</b> — Tackle Soil Compaction, Boost Food Production 🌾<br/>
Lomba Esai World Soil Day 2026
</div>
