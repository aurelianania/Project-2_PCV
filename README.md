# Proyek 2 — Pengukuran Subjek & Objek dengan Stereo Camera
 
Mata kuliah Pengolahan Citra dan Video · Departemen Teknik Komputer · ITS
 
**Nama / NRP:** [ISI nama dan NRP]
**Video rekaman hasil:** [ISI tautan Drive/YouTube — video `hasil_objek.mp4`]
 
Program mengukur ukuran sebenarnya (cm) dari **subjek** (segmen tubuh: ubun-ubun → ujung baju) dan **objek yang dipegang** menggunakan video dari stereo camera yang dikalibrasi sendiri. Hanya OpenCV dan NumPy yang dipakai.
 
---
 
## 1. Setup
 
| Item | Nilai |
|---|---|
| Kamera | 2 kamera USB terpisah (stereo rig), format MJPG |
| Resolusi per kamera | 1280 × 720 (video rekaman side-by-side 2560 × 720) |
| Baseline fisik (penggaris) | ± 10,3 cm |
| Papan kalibrasi | papan catur 10 × 7 kotak → 9 × 6 *inner corners*, 1 kotak = [ISI] cm |
| Pasangan gambar kalibrasi | 34 diambil, 28 dipakai (6 dibuang karena error > 0,6 px) |
| Objek yang dipegang | [ISI nama objek], ukuran asli 10 × 10,8 cm (sisi yang menghadap kamera) |
| Jarak subjek–kamera | ± 225 cm (meteran) |
| Resolusi pemrosesan | 1280 × 720 |
 
**Catatan keterbatasan ruang:** ruangan sempit dan sudut pandang lensa sempit (f ≈ 1172 px), sehingga pada jarak ±2,3 m seluruh tubuh (kaki) tidak masuk frame. Karena itu yang diukur pada subjek adalah **segmen tubuh dari ubun-ubun sampai ujung baju**, dibandingkan dengan pengukuran manual untuk segmen yang sama.
 
## 2. Struktur repo & cara menjalankan
 
```
common.py              konfigurasi, fungsi bersama, rumus Z = f·B/d
capture_calib.py       ambil pasangan gambar chessboard (2 kamera)
calibrate.py           kalibrasi kamera + stereo + rectify -> calib.npz
record.py              rekam video stereo (side-by-side)
check_rectification.py bukti rectification (garis horizontal + |dy|)
ukur_objek.py          PROGRAM UTAMA: pilih objek (drag kotak), pelacakan + pengukuran tiap frame,
                       tinggi badan (2 titik dilacak Lucas-Kanade), video hasil + summary
ukur_klik.py           pengukuran manual berbasis klik 2 titik (pembanding)
measure.py             pipeline otomatis berbasis background subtraction (P12)
measure_click.py       jalur cadangan berbasis klik
hsv_picker.py          bantu memilih rentang warna HSV
calib.npz              parameter hasil kalibrasi
```
 
```bash
pip install -r requirements.txt
python capture_calib.py                      # ambil 25-40 pasang chessboard
python calibrate.py --max-err 0.6            # kalibrasi -> calib.npz
python record.py --out orang_2m.mp4          # rekam video
python check_rectification.py --video orang_2m.mp4 --swap
python ukur_objek.py --video orang_2m.mp4 --swap --frame 510 --body --manual 10.8 10 --manual-body [ISI]
```
 
`--swap` dipakai karena video `orang_2m.mp4` terekam dengan urutan kiri–kanan tertukar relatif terhadap kalibrasi (lihat bagian 4).
 
## 3. Kalibrasi
 
| Besaran | Nilai |
|---|---|
| RMS reprojection kamera kiri | 0,266 px |
| RMS reprojection kamera kanan | 0,269 px |
| RMS stereo | 0,349 px |
| Focal length hasil rectify | 1172,4 px |
| Baseline hasil kalibrasi \|T\| | 10,53 cm |
| Baseline hasil penggaris | ± 10,3 cm (selisih ≈ 2 mm) |
 
Semua RMS berada di bawah 0,5 px, dan baseline hasil kalibrasi cocok dengan pengukuran fisik, yang sekaligus memverifikasi bahwa ukuran kotak papan dan jumlah *inner corners* yang diberikan sudah benar.
 
Prosedur: 34 pasang gambar dengan variasi jarak, posisi, dan kemiringan papan; `findChessboardCorners` + `cornerSubPix`; `calibrateCamera` per kamera; `stereoCalibrate` (intrinsik tetap); `stereoRectify`. Pasangan dengan error per-gambar > 0,6 px dibuang lalu kalibrasi diulang.
 
## 4. Rectification
 
Video `orang_2m.mp4` mulanya menghasilkan rectification yang gagal (tidak ada pasangan titik yang valid). Penyebabnya, video direkam sebelum urutan indeks kamera kiri/kanan dikoreksi, sehingga sisi kiri dan kanan tertukar relatif terhadap kalibrasi. Dengan menukar kedua sisi (`--swap`) rectification berhasil:
 
| | rata-rata abs(dy) antar titik cocok (ORB, 300 pasangan terbaik) |
|---|---|
| Sebelum rectification | 39,75 px |
| **Sesudah rectification** | **1,26 px** (median 1,20 px, n = 300) |
 
Gambar dengan garis horizontal tiap 40 px (titik yang sama harus berada pada garis yang sama):
 
| Sebelum | Sesudah |
|---|---|
| ![sebelum](rectify_before.png) | ![sesudah](rectify_after.png) |
 
## 5. Disparity dan jarak
 
Disparity dihitung dengan `cv2.StereoSGBM` pada pasangan gambar yang sudah di-rectify. Jarak dihitung dengan
 
- `Z = f · B / d`, dengan f = 1172,4 px, B = 10,53 cm, d = disparity (px)
- `X = (u − cx) · Z / f`, `Y = (v − cy) · Z / f`
 
Jarak diambil dari **median disparity** di dalam mask/area objek (bukan satu piksel) agar tahan noise.
 
Peta disparity dan mask: ![disparity](hasil_2m_disparity.png) ![mask](hasil_2m_mask.png)
 
Jarak objek hasil program ±228 cm, jarak manual (meteran) 225 cm.
 
## 6. Metode pengukuran
 
1. **Rectification** pasangan frame kiri–kanan memakai `calib.npz`.
2. **Objek:** pengguna men-drag kotak di sekitar objek pada satu frame. Objek disegmentasi dengan GrabCut, lalu **dilacak di tiap frame** dengan GrabCut berbasis mask frame sebelumnya (dengan pengaman perubahan luas; bila ragu mask dipertahankan dan ditandai `TRACK LOST`).
3. **Ukuran objek:** `minAreaRect` pada kontur → empat sudut → konversi ke 3D memakai median disparity objek → panjang sisi dalam cm (asumsi: sisi depan objek kira-kira tegak lurus kamera).
4. **Tinggi badan (segmen):** dua titik (ubun-ubun, ujung baju) dipilih sekali, lalu dilacak tiap frame dengan **Lucas–Kanade optical flow** (dengan pemeriksaan maju-mundur). Kedalaman badan = median disparity pada jalur vertikal di antara kedua titik; panjang = jarak Euclidean 3D kedua titik.
5. Hasil dihitung ulang tiap beberapa frame, dilaporkan sebagai **median ± std** dari seluruh frame terukur, dan ditampilkan pada panel samping di video hasil bersama fps dan resolusi pemrosesan.
 
## 7. Hasil dan evaluasi
 
Ukuran manual diukur dengan penggaris/meteran pada sisi yang sama dengan yang diukur program.
 
### 7.1 Objek (pengukuran klik 2 titik pada 15 frame, `ukur_klik.py`)
 
| Besaran | Manual (cm) | Program (cm) | Error (cm) | Error (%) |
|---|---|---|---|---|
| Ukuran 1 (panjang) | 10,0 | 10,92 | +0,92 | 9,2 |
| Ukuran 2 (tinggi) | 10,8 | 9,74 | −1,06 | 9,8 |
| Jarak objek–kamera | 225 | 228,5 | +3,5 | 1,6 |
 
![pengukuran klik](ukur_klik.png)
 
### 7.2 Objek dan tinggi badan (pelacakan otomatis, `ukur_objek.py`)
 
| Besaran | Manual (cm) | Program: median (cm) | std (cm) | Error (cm) | Error (%) |
|---|---|---|---|---|---|
| Objek — sisi panjang | 10,8 | [ISI] | [ISI] | [ISI] | [ISI] |
| Objek — sisi pendek | 10,0 | [ISI] | [ISI] | [ISI] | [ISI] |
| Segmen tubuh (ubun-ubun → ujung baju) | [ISI] | [ISI] | [ISI] | [ISI] | [ISI] |
| Jarak subjek–kamera | [ISI] | [ISI] | [ISI] | [ISI] | [ISI] |
 
Kinerja: [ISI] fps pada 1280 × 720.
 
[ISI: tambahkan cuplikan layar video hasil (video + panel samping) di sini]
 
### 7.3 Tren error terhadap jarak (opsional, jika ada rekaman jarak lain)
 
| Jarak | Error segmen tubuh (%) | Error objek (%) |
|---|---|---|
| [ISI] | | |
 
## 8. Analisis error
 
**Mengapa meleset.** Pada pengukuran klik, ukuran objek meleset ±1 cm (sekitar 9–10 %) sedangkan jarak hanya meleset 1,6 %. Karena kedua sisi meleset ke arah berlawanan, penyebab utamanya bukan skala jarak (yang akan menggeser kedua sisi searah) melainkan ketidaktepatan penentuan titik ujung. Pada jarak ±229 cm dengan f = 1172 px, satu piksel gambar setara ±0,2 cm, sehingga selisih 2–3 piksel per ujung (wajar pada tepi objek putih yang kontrasnya rendah terhadap latar) sudah menghasilkan error ±1 cm.
 
**Presisi vs akurasi.** Deviasi standar antar frame sangat kecil (≈ 0,01 cm) karena objek dan titik klik tetap; ini hanya mencerminkan presisi, bukan akurasi.
 
**Sensitivitas stereo.** Galat jarak dari satu piksel disparity adalah ΔZ ≈ Z² / (f·B) = 229² / (1172 · 10,53) ≈ 4,2 cm. Galat jarak 3,5 cm yang teramati sejalan dengan sensitivitas ini. Karena baseline hanya 10,5 cm, akurasi akan menurun cepat pada jarak lebih jauh.
 
**Faktor lain:**
- Asumsi sisi objek dan badan menghadap tegak lurus kamera; kemiringan kecil ikut menambah error.
- Objek putih dan baju polos memiliki tekstur rendah sehingga disparity pada area tersebut kurang andal (dimitigasi dengan median pada area dan pelacakan 2 titik).
- Segmentasi GrabCut dapat ikut memuat bagian tangan sehingga kotak objek sedikit lebih besar dari objek sebenarnya.
- Selisih baseline kalibrasi dan penggaris (≈ 2 mm) dan galat kalibrasi (RMS 0,27–0,35 px) berkontribusi kecil.
- [ISI: faktor lain yang kamu amati saat menjalankan program]
 
## 9. Keterbatasan
 
- Tinggi badan penuh tidak dapat diukur karena kaki tidak masuk frame; yang diukur adalah segmen ubun-ubun → ujung baju.
- Dimensi kedalaman objek (sisi yang tidak menghadap kamera) tidak terlihat dan tidak diukur.
- Pelacakan berbasis GrabCut dapat kehilangan objek bila bergerak sangat cepat atau tertutup tangan.
- Titik awal badan dipilih secara manual (satu kali), kemudian dilacak otomatis.
 