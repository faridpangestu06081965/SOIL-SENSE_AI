/*
 * ============================================================================
 *  SOIL-SENSE AI — Firmware Smart Penetrometer (ESP32)
 * ============================================================================
 *  Smart Penetrometer & Soil Compaction Predictor berbasis Sensor Fusi.
 *
 *  Perangkat membaca tiga sensor sekaligus (sensor fusi) lalu mengirimkan
 *  hasilnya sebagai JSON (HTTP POST) ke endpoint /api/predict pada backend
 *  FastAPI SOIL-SENSE AI.
 *
 *  SENSOR YANG DIGUNAKAN
 *  ---------------------
 *   1) Load Cell S-Type 50 kg + Modul HX711 -> gaya tekan penetrasi (kg) -> MPa
 *   2) Ultrasonik HC-SR04        -> jarak/kedalaman penetrasi (cm)
 *      (Alternatif lebih presisi: sensor ToF VL53L0X — lihat bagian OPSI VL53L0X)
 *   3) Sensor Kelembapan Kapasitif -> kadar air tanah (%) via ADC
 *
 *  RUMUS KONVERSI RESISTENSI (KERUCUT PENETROMETER)
 *  ------------------------------------------------
 *     Luas penampang kerucut  A = 1.29 cm^2 = 1.29e-4 m^2
 *     Gaya tekan              F = massa_kg * 9.81   (Newton)
 *     Tegangan                P = F / A             (Pascal)
 *     Konversi ke MPa         P_MPa = F / (1.29e-4 * 1e6) = F / 129.0
 *
 *  LIBRARY YANG DIBUTUHKAN (Arduino IDE > Library Manager)
 *  -------------------------------------------------------
 *     - "HX711 Arduino Library" (bogde)
 *     - "ArduinoJson" (Benoit Blanchon)
 *     - ESP32 board package (Espressif) via Boards Manager
 *
 *  WIRING RINGKAS (default — sesuai wiring_diagram.svg)
 *  ---------------------------------------------------
 *     HX711  : VCC -> 3V3, GND -> GND, DOUT -> GPIO 32, SCK -> GPIO 33
 *     HC-SR04: VCC -> 5V,  GND -> GND, TRIG -> GPIO 5,  ECHO -> GPIO 18
 *              (ECHO 5V wajib diturunkan via pembagi tegangan R1 1k / R2 2k)
 *     Moisture (kapasitif): VCC -> 3V3, GND -> GND, AOUT -> GPIO 34 (ADC1, input-only)
 * ============================================================================
 */

#include <WiFi.h>
#include <HTTPClient.h>
#include <ArduinoJson.h>
#include <HX711.h>

// ----------------------------- KONFIGURASI ---------------------------------
// Ganti sesuai jaringan & alamat server backend Anda.
const char* WIFI_SSID     = "GANTI_NAMA_WIFI";
const char* WIFI_PASSWORD = "GANTI_PASSWORD_WIFI";

// Alamat server FastAPI (IP LAN komputer yang menjalankan backend).
// Contoh: "http://192.168.1.10:8000/api/predict"
const char* SERVER_URL     = "http://192.168.1.10:8000/api/predict";
const char* DEVICE_ID      = "SOIL-SENSE-01";

// ----------------------------- PIN MAPPING ---------------------------------
// Harus sama persis dengan diagram wiring (wiring_diagram.svg).
#define HX711_DOUT    32   // HX711 DOUT  -> GPIO 32
#define HX711_SCK     33   // HX711 SCK   -> GPIO 33
#define TRIG_PIN       5   // HC-SR04 TRIG -> GPIO 5
#define ECHO_PIN      18   // HC-SR04 ECHO -> GPIO 18 (via divider R1 1k / R2 2k)
#define MOISTURE_PIN  34   // Moisture AOUT -> GPIO 34 (ADC1, input-only)

// --------------------------- KONSTANTA FISIKA ------------------------------
const float AREA_CM2       = 1.29;                 // luas kerucut penetrometer
const float AREA_M2        = 1.29e-4;              // dalam meter persegi
const float GRAVITY        = 9.81;                 // m/s^2
const float DIVISOR_MPA    = 129.0;                // F(N) / 129 = MPa

// Faktor kalibrasi load cell S-Type 50 kg (≈490 N): nilai_raw HX711 per 1 kg.
// Lakukan kalibrasi: gantung beban diketahui, hitung (raw - offset)/massa_kg.
// Nilai awal di bawah adalah perkiraan; sesuaikan dengan hasil kalibrasi nyata.
const float LOADCELL_CALIBRATION = 420.0;

// Kalibrasi kelembapan kapasitif (nilai ADC mentah pada kondisi kering & jenuh).
const int   MOISTURE_RAW_DRY   = 3200;   // udara / sangat kering
const int   MOISTURE_RAW_WET   = 1300;   // setelah dijenuhkan air
const float MOISTURE_MIN_PCT   = 10.0;   // dibatasi sesuai rentang dataset ML
const float MOISTURE_MAX_PCT   = 45.0;

// ------------------------------- OBJEK --------------------------------------
HX711 scale;

// --------------------------- VARIABEL GLOBAL --------------------------------
float offsetLoadCell = 0.0;   // tare (nol) saat belum menyentuh tanah
float jarakReferensi = 0.0;   // jarak sensor ke permukaan tanah sebelum menusuk

// ============================================================================
//  UTILITAS
// ============================================================================

// Rata-rata beberapa pembacaan ADC untuk meredam noise.
float bacaAdcRataRata(int pin, int jumlah = 10) {
  long total = 0;
  for (int i = 0; i < jumlah; i++) {
    total += analogRead(pin);
    delay(5);
  }
  return total / (float)jumlah;
}

// Mengukur jarak dengan HC-SR04 (cm). Mengembalikan -1 bila timeout.
float bacaJarakUltrasonik() {
  digitalWrite(TRIG_PIN, LOW);
  delayMicroseconds(2);
  digitalWrite(TRIG_PIN, HIGH);
  delayMicroseconds(10);
  digitalWrite(TRIG_PIN, LOW);

  // Timeout 30 ms (~5 m). Sesuaikan bila perlu.
  long durasi = pulseIn(ECHO_PIN, HIGH, 30000);
  if (durasi == 0) return -1.0;

  // Kecepatan suara ~343 m/s => jarak = durasi * 0.0343 / 2 (cm)
  return (durasi * 0.0343) / 2.0;
}

// Mengubah nilai ADC kelembapan menjadi persen (%).
float hitungKelembapanPersen() {
  float raw = bacaAdcRataRata(MOISTURE_PIN);
  // Pemetaan linear: raw kering -> kering%, raw basah -> basah%
  float pct = map((long)raw, MOISTURE_RAW_DRY, MOISTURE_RAW_WET,
                  (long)(MOISTURE_MIN_PCT * 100), (long)(MOISTURE_MAX_PCT * 100)) / 100.0;
  return constrain(pct, MOISTURE_MIN_PCT, MOISTURE_MAX_PCT);
}

// Mengubah beban (kg) menjadi resistensi penetrasi (MPa).
float hitungResistensiMPa(float massaKg) {
  if (massaKg < 0) massaKg = 0;
  float gayaNewton = massaKg * GRAVITY;      // F = m.g
  float mpa = gayaNewton / DIVISOR_MPA;      // P = F / 129
  return constrain(mpa, 0.0, 5.0);
}

// ============================================================================
//  WIFI
// ============================================================================
void sambungWifi() {
  Serial.printf("[WiFi] Menghubungkan ke %s", WIFI_SSID);
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

  unsigned long mulai = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - mulai < 15000) {
    Serial.print(".");
    delay(500);
  }

  if (WiFi.status() == WL_CONNECTED) {
    Serial.println();
    Serial.print("[WiFi] Terhubung. IP: ");
    Serial.println(WiFi.localIP());
  } else {
    Serial.println("\n[WiFi] Gagal terhubung. Perangkat akan mencoba ulang.");
  }
}

// ============================================================================
//  KALIBRASI AWAL
// ============================================================================
void kalibrasiAwal() {
  Serial.println("[Kalibrasi] Menyiapkan load cell...");
  scale.begin(HX711_DOUT, HX711_SCK);
  scale.set_scale(LOADCELL_CALIBRATION);

  delay(500);
  offsetLoadCell = scale.get_units(15);   // tare: anggap kondisi awal = 0 kg
  Serial.printf("[Kalibrasi] Offset tare = %.3f kg\n", offsetLoadCell);

  Serial.println("[Kalibrasi] Mengukur jarak referensi permukaan tanah...");
  jarakReferensi = bacaJarakUltrasonik();
  if (jarakReferensi < 0) jarakReferensi = 0;
  Serial.printf("[Kalibrasi] Jarak referensi = %.2f cm\n", jarakReferensi);
}

// ============================================================================
//  PENGIRIMAN DATA KE SERVER
// ============================================================================
bool kirimKeServer(float kedalamanCm, float kelembapanPersen, float resistensiMpa) {
  if (WiFi.status() != WL_CONNECTED) {
    Serial.println("[HTTP] WiFi terputus, mencoba menyambung ulang...");
    sambungWifi();
    if (WiFi.status() != WL_CONNECTED) return false;
  }

  StaticJsonDocument<384> doc;
  doc["kedalaman_cm"]     = round(kedalamanCm * 10) / 10.0;
  doc["kelembapan_persen"] = round(kelembapanPersen * 10) / 10.0;
  doc["resistensi_mpa"]   = round(resistensiMpa * 100) / 100.0;
  doc["jenis_tanah"]      = "Lempung";   // ubah manual / tambahkan pemilih jenis tanah
  doc["sumber"]           = "esp32";
  doc["device_id"]        = DEVICE_ID;
  // Koordinat GPS opsional (bila modul GPS tersedia) — kosongkan bila tidak ada.
  // doc["lat"] = ...;  doc["lng"] = ...;

  String payload;
  serializeJson(doc, payload);

  HTTPClient http;
  http.begin(SERVER_URL);
  http.addHeader("Content-Type", "application/json");
  http.setTimeout(8000);

  int kode = http.POST(payload);
  bool sukses = (kode >= 200 && kode < 300);

  Serial.printf("[HTTP] POST %s\n", SERVER_URL);
  Serial.printf("[HTTP] Body   : %s\n", payload.c_str());
  Serial.printf("[HTTP] Status : %d %s\n", kode, sukses ? "(OK)" : "(GAGAL)");
  if (sukses) {
    Serial.printf("[HTTP] Respons: %s\n", http.getString().c_str());
  }

  http.end();
  return sukses;
}

// ============================================================================
//  SETUP
// ============================================================================
void setup() {
  Serial.begin(115200);
  delay(300);
  Serial.println("\n==============================================");
  Serial.println(" SOIL-SENSE AI — Smart Penetrometer (ESP32)");
  Serial.println("==============================================");

  pinMode(TRIG_PIN, OUTPUT);
  pinMode(ECHO_PIN, INPUT);
  analogReadResolution(12);   // ADC 12-bit (0-4095)

  sambungWifi();
  kalibrasiAwal();

  Serial.println("[Siap] Mulai proses penusukan penetrometer ke tanah...\n");
}

// ============================================================================
//  LOOP UTAMA
// ============================================================================
void loop() {
  // --- 1) Baca sensor -------------------------------------------------------
  float massaKg = scale.get_units(5) - offsetLoadCell;
  float resistensiMpa = hitungResistensiMPa(massaKg);

  // Kedalaman = jarak referensi - jarak saat ini (penetrometer turun ke tanah)
  float jarakSekarang = bacaJarakUltrasonik();
  float kedalamanCm = (jarakSekarang > 0) ? (jarakReferensi - jarakSekarang) : 0.0;
  kedalamanCm = constrain(kedalamanCm, 0.0, 45.0);

  float kelembapanPersen = hitungKelembapanPersen();

  // --- 2) Tampilkan di Serial Monitor --------------------------------------
  Serial.printf("Kedalaman: %5.1f cm | Kelembapan: %5.1f %% | Resistensi: %4.2f MPa\n",
                kedalamanCm, kelembapanPersen, resistensiMpa);

  // --- 3) Kirim ke server (mis. hanya saat kedalaman > 1 cm) ---------------
  if (kedalamanCm > 1.0) {
    kirimKeServer(kedalamanCm, kelembapanPersen, resistensiMpa);
  } else {
    Serial.println("[Info] Penetrometer belum masuk tanah (kedalaman < 1 cm), belum dikirim.");
  }

  // --- 4) Jeda sampling (sesuaikan laju penusukan) -------------------------
  delay(2000);
}

/* ============================================================================
 *  CATATAN / OPSI PENGEMBANGAN
 * ============================================================================
 *  A) Menggunakan VL53L0X (ToF, lebih presisi dari HC-SR04):
 *     - Install library "Adafruit VL53L0X".
 *     - Ganti fungsi bacaJarakUltrasonik() dengan vl53.readRangeContinuousMillimeters()/10.
 *
 *  B) Kalibrasi load cell S-Type 50 kg (≈490 N):
 *     1) Pastikan tanpa beban -> kirim perintah tare.
 *     2) Letakkan beban diketahui (mis. 20 kg) -> catat (raw - offset).
 *     3) LOADCELL_CALIBRATION = (raw - offset) / massa_kg.
 *
 *  C) Menambah GPS (mis. NEO-6M) untuk mengisi lat/lng otomatis:
 *     - Uncomment bagian doc["lat"], doc["lng"] pada fungsi kirimKeServer().
 *
 *  D) Untuk hemat daya, gunakan deep sleep di antara pengukuran:
 *     esp_sleep_enable_timer_wakeup(60ULL * 1000000ULL);
 *     esp_deep_sleep_start();
 * ============================================================================ */
