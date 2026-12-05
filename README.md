# Proyek 2 — Pengukuran Subjek & Objek dengan Stereo Camera

> TEMPLATE: ganti semua `[ISI ...]` dengan data asli Anda sebelum dikumpulkan.

**Nama / NRP:** [ISI]  
**Video rekaman:** [ISI link Drive/YouTube atau embed]

## 1. Setup
| Item | Nilai |
|---|---|
| Kamera | [ISI model, 2 kamera terpisah] |
| Resolusi per kamera | [ISI mis. 1280x720] |
| Baseline fisik (penggaris) | [ISI] cm |
| Papan catur | [ISI] kotak, inner corners 8x5, 1 kotak = [ISI] cm |
| Jumlah pasangan kalibrasi | [ISI] |
| Objek yang dipegang | [ISI nama], ukuran asli [P x L x T] cm |
| Jarak rekam | [ISI] cm |

## 2. Cara menjalankan
```bash
pip install -r requirements.txt
python capture_calib.py            # ambil pasangan chessboard
python calibrate.py --max-err 0.6  # -> calib.npz
python record.py --out latar.mp4   # rekam TANPA orang
python record.py --out orang.mp4   # rekam orang + objek
python check_rectification.py --video orang.mp4
python hsv_picker.py --video orang.mp4
python measure.py --video orang.mp4 --background latar.mp4 --hsv "..." --out hasil
```

## 3. Kalibrasi
- RMS kiri / kanan / stereo: [ISI] / [ISI] / [ISI] px
- Baseline hasil kalibrasi |T|: [ISI] cm vs penggaris [ISI] cm
- Pasangan yang dibuang & alasannya: [ISI]

## 4. Rectification
Gambar `rectify_before.png` dan `rectify_after.png` (garis hijau horizontal tiap 40 px):

[ISI gambar]

| | mean abs(dy) antar titik cocok |
|---|---|
| Sebelum | [ISI] px |
| Sesudah | [ISI] px |

## 5. Disparity & jarak
Peta disparity: [ISI gambar]. Jarak = `Z = f·B/d` (median di dalam mask). Hasil: subjek [ISI] cm, objek [ISI] cm.

## 6. Metode pengukuran
1. Model latar = median frame tanpa orang; ambang T = μ+3σ dari noise latar.
2. Selisih → threshold → opening/closing → connected components → blob terbesar = subjek.
3. Objek = segmentasi HSV di dalam blob; subjek = blob dikurangi objek.
4. Tinggi = jarak Euclidean 3D titik kepala–kaki; objek = sisi `minAreaRect` dan bounding box (asumsi sisi depan tegak lurus kamera).
5. Median/rata-rata dari banyak frame.

## 7. Evaluasi
| Besaran | Manual (cm) | Program (cm) | Error (cm) | Error (%) |
|---|---|---|---|---|
| Tinggi subjek | | | | |
| Panjang objek | | | | |
| Lebar objek | | | | |
| Tinggi objek | | | | |

Tren error terhadap jarak:

| Jarak | Error tinggi (%) |
|---|---|
| [ISI] | |

## 8. Analisis error
[ISI: penyebab meleset, mis. papan tidak rata, RMS kalibrasi, area polos pada baju, bayangan masuk mask, jarak jauh/baseline kecil, kaki/kepala terpotong, dan solusi yang dicoba.]

## 9. Keterbatasan
- Dimensi kedalaman objek (sisi yang tidak menghadap kamera) tidak terlihat.
- [ISI]
