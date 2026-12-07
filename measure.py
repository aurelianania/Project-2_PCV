"""Program utama: video stereo -> tinggi subjek & dimensi objek (cm).
Contoh (video lama yang kiri-kanannya tertukar -> pakai --swap):
  python measure.py --video orang_2m.mp4 --background latar.mp4 --swap --swap-bg --pick \
      --hsv "100 120 60 130 255 255" --out hasil_2m
Video = satu file side-by-side (kiri|kanan) hasil record.py."""
import argparse, csv, time
import cv2, numpy as np
from common import *

ap = argparse.ArgumentParser()
ap.add_argument("--video", required=True, help="video side-by-side berisi orang + objek")
ap.add_argument("--background", required=True, help="video side-by-side TANPA orang (model latar)")
ap.add_argument("--swap", action="store_true", help="tukar kiri-kanan pada --video")
ap.add_argument("--swap-bg", action="store_true", help="tukar kiri-kanan pada --background")
ap.add_argument("--pick", action="store_true", help="klik 2 titik tubuh (kalau badan tidak full di frame)")
ap.add_argument("--pick-frame", type=int, default=150, help="nomor frame untuk klik titik")
ap.add_argument("--points", help='titik sudah dipilih: "u1 v1 u2 v2" (hasil --pick sebelumnya)')
ap.add_argument("--hsv", help='rentang warna objek "h1 s1 v1 h2 s2 v2" (dari hsv_picker.py)')
ap.add_argument("--calib", default=CALIB_FILE)
ap.add_argument("--out", default="hasil")
ap.add_argument("--step", type=int, default=3, help="hitung disparity tiap N frame (hemat fps)")
ap.add_argument("--max-frames", type=int, default=0, help="batasi jumlah frame (0 = semua)")
ap.add_argument("--num-disp", type=int, default=128, help="kelipatan 16")
ap.add_argument("--min-area", type=int, default=3000)
ap.add_argument("--show", action="store_true")
a = ap.parse_args()

rect = load_rectifier(a.calib)
P1, B, SIZE = rect["P1"], rect["B"], rect["size"]
se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
sgbm = cv2.StereoSGBM_create(minDisparity=0, numDisparities=a.num_disp, blockSize=5,
                             P1=8 * 3 * 25, P2=32 * 3 * 25, uniquenessRatio=10,
                             speckleWindowSize=100, speckleRange=2, disp12MaxDiff=1)


def gray_blur(img):
    return cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0)


def read_rectified(cap, swap=False):
    ok, f = cap.read()
    if not ok:
        return None, None
    l, r = split_sbs(f)
    if swap:
        l, r = r, l
    if (l.shape[1], l.shape[0]) != SIZE:
        raise SystemExit(f"resolusi video {l.shape[1]}x{l.shape[0]} != resolusi kalibrasi {SIZE}")
    return rectify(rect, l, r)


# ---------- 0. pilih titik tubuh dengan klik (opsional) ----------
def pick_points(path, frame_no, swap):
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
    rl, _ = read_rectified(cap, swap)
    assert rl is not None, "frame untuk klik tidak terbaca"
    s, pts = 0.8, []
    show = cv2.resize(rl, None, fx=s, fy=s)

    def click(e, x, y, *_):
        if e == cv2.EVENT_LBUTTONDOWN and len(pts) < 2:
            pts.append((int(x / s), int(y / s)))

    cv2.namedWindow("pilih titik")
    cv2.setMouseCallback("pilih titik", click)
    msg = ["klik 1: UBUN-UBUN", "klik 2: titik BAWAH yg jelas (mis. ujung baju/ikat pinggang)",
           "ENTER = lanjut | r = ulang"]
    while True:
        vis = show.copy()
        for (u, v) in pts:
            cv2.circle(vis, (int(u * s), int(v * s)), 5, (0, 0, 255), -1)
        cv2.putText(vis, msg[min(len(pts), 2)], (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow("pilih titik", vis)
        k = cv2.waitKey(20) & 0xFF
        if k == 13 and len(pts) == 2:
            break
        if k == ord("r"):
            pts.clear()
    cv2.destroyWindow("pilih titik")
    print(f'titik terpilih -> bisa dipakai ulang: --points "{pts[0][0]} {pts[0][1]} {pts[1][0]} {pts[1][1]}"')
    return pts[0], pts[1]


PTS = None
if a.points:
    v = [int(x) for x in a.points.split()]
    PTS = ((v[0], v[1]), (v[2], v[3]))
elif a.pick:
    PTS = pick_points(a.video, a.pick_frame, a.swap)

# ---------- 1. model latar (median frame tanpa orang) + ambang dari statistik noise ----------
cap = cv2.VideoCapture(a.background)
stack = []
while len(stack) < 60:
    rl, _ = read_rectified(cap, a.swap_bg)
    if rl is None:
        break
    stack.append(gray_blur(rl))
assert len(stack) >= 10, "video latar terlalu pendek"
bg = np.median(np.stack(stack), axis=0).astype(np.uint8)
noise = np.concatenate([cv2.absdiff(s, bg).ravel() for s in stack[::5]]).astype(np.float32)
T = max(float(noise.mean() + 3 * noise.std()), 15.0)
print(f"model latar dari {len(stack)} frame, ambang T = {T:.1f}")


def largest(mask, min_area):
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask)
    if n <= 1:
        return None
    i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    return (lab == i).astype(np.uint8) * 255 if st[i, cv2.CC_STAT_AREA] >= min_area else None


def clean(m):
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, se)
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, se)


def segment(rl):
    fg = clean(((cv2.absdiff(gray_blur(rl), bg) > T) * 255).astype(np.uint8))
    fg = largest(fg, a.min_area)           # blob terbesar = orang + objek yang dipegang
    if fg is None:
        return None, None
    obj = None
    if a.hsv:
        lo = np.array(a.hsv.split()[:3], int)
        hi = np.array(a.hsv.split()[3:], int)
        c = cv2.inRange(cv2.cvtColor(rl, cv2.COLOR_BGR2HSV), lo, hi)
        c = clean(cv2.bitwise_and(c, fg))
        obj = largest(c, 400)
    person = fg if obj is None else cv2.bitwise_and(fg, cv2.bitwise_not(cv2.dilate(obj, se, iterations=2)))
    person = largest(clean(person), a.min_area)
    return person, obj


def point3d(u, v, disp, mask, r, d_fallback):
    """3D di (u,v): median disparity valid dalam jendela (di dalam mask) -> robust thd noise tepi."""
    h, w = disp.shape
    u, v = int(np.clip(u, 0, w - 1)), int(np.clip(v, 0, h - 1))
    y0, y1, x0, x1 = max(0, v - r), min(h, v + r + 1), max(0, u - r), min(w, u + r + 1)
    win, mw = disp[y0:y1, x0:x1], mask[y0:y1, x0:x1] > 0
    vals = win[mw & (win > 1.0)]
    d = float(np.median(vals)) if vals.size >= 5 else d_fallback
    return backproject(u, v, d, P1, B), d


def median_disp(disp, mask):
    v = disp[(mask > 0) & (disp > 1.0)]
    return float(np.median(v)) if v.size > 50 else None


def measure_person(person, disp):
    d0 = median_disp(disp, person)
    if d0 is None:
        return None
    terpotong = False
    if PTS is not None:                      # mode klik: ubun-ubun -> titik bawah pilihan
        (ut, vt), (ub, vb) = PTS
        m = cv2.dilate(person, se, iterations=6)
    else:                                    # mode otomatis: titik tertinggi & terendah mask
        ys, xs = np.where(person > 0)
        vt, vb = int(ys.min()), int(ys.max())
        ut = int(np.median(xs[ys <= vt + 5]))
        ub = int(np.median(xs[ys >= vb - 5]))
        terpotong = vb >= SIZE[1] - 3
        m = person
    Pt, _ = point3d(ut, vt, disp, m, 10, d0)
    Pb, _ = point3d(ub, vb, disp, m, 10, d0)
    return dict(tinggi=float(np.linalg.norm(Pt - Pb)), jarak=float(backproject(0, 0, d0, P1, B)[2]),
                top=(ut, vt), bot=(ub, vb), terpotong=terpotong)


def measure_object(obj, disp):
    d0 = median_disp(disp, obj)
    if d0 is None:
        return None
    cnt = max(cv2.findContours(obj, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea)
    box = cv2.boxPoints(cv2.minAreaRect(cnt))
    P = [backproject(u, v, d0, P1, B) for u, v in box]       # asumsi: sisi depan objek ~ tegak lurus kamera
    e = sorted([np.linalg.norm(P[0] - P[1]), np.linalg.norm(P[1] - P[2])], reverse=True)
    x, y, w, h = cv2.boundingRect(cnt)
    lebar = np.linalg.norm(backproject(x, y, d0, P1, B) - backproject(x + w, y, d0, P1, B))
    tinggi = np.linalg.norm(backproject(x, y, d0, P1, B) - backproject(x, y + h, d0, P1, B))
    return dict(sisi_panjang=float(e[0]), sisi_pendek=float(e[1]), lebar_bbox=float(lebar),
                tinggi_bbox=float(tinggi), jarak=float(P[0][2]), box=box.astype(int))


# ---------- 2. loop video ----------
cap = cv2.VideoCapture(a.video)
fps_src = cap.get(cv2.CAP_PROP_FPS) or 30.0
writer = cv2.VideoWriter(a.out + ".mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps_src, SIZE)
rows, n, t0, last, saved, n_cut = [], 0, time.time(), None, False, 0
while True:
    rl, rr = read_rectified(cap, a.swap)
    if rl is None:
        break
    n += 1
    if a.max_frames and n > a.max_frames:
        break
    if n % a.step == 0:
        person, obj = segment(rl)
        if person is not None:
            disp = sgbm.compute(cv2.cvtColor(rl, cv2.COLOR_BGR2GRAY),
                                cv2.cvtColor(rr, cv2.COLOR_BGR2GRAY)).astype(np.float32) / 16.0
            mp = measure_person(person, disp)
            mo = measure_object(obj, disp) if obj is not None else None
            if mp:
                last = (mp, mo)
                n_cut += int(mp["terpotong"])
                rows.append(dict(frame=n, jarak_subjek=mp["jarak"], tinggi_subjek=mp["tinggi"],
                                 **({} if mo is None else {k: mo[k] for k in
                                     ("jarak", "sisi_panjang", "sisi_pendek", "lebar_bbox", "tinggi_bbox")})))
                if not saved:
                    dv = cv2.applyColorMap(cv2.convertScaleAbs(disp, alpha=255.0 / a.num_disp), cv2.COLORMAP_JET)
                    cv2.imwrite(a.out + "_disparity.png", dv)
                    cv2.imwrite(a.out + "_mask.png", cv2.hconcat([person] + ([obj] if obj is not None else [])))
                    saved = True
    vis = rl.copy()
    if last:
        mp, mo = last
        cv2.circle(vis, mp["top"], 6, (0, 0, 255), -1)
        cv2.circle(vis, mp["bot"], 6, (0, 0, 255), -1)
        cv2.line(vis, mp["top"], mp["bot"], (0, 255, 0), 2)
        label = "segmen" if (PTS is not None or mp["terpotong"]) else "tinggi"
        cv2.putText(vis, f"{label} {mp['tinggi']:.1f} cm | jarak {mp['jarak']:.0f} cm", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        if mo:
            cv2.polylines(vis, [mo["box"]], True, (255, 0, 0), 2)
            cv2.putText(vis, f"objek {mo['sisi_panjang']:.1f} x {mo['sisi_pendek']:.1f} cm", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
    fps = n / (time.time() - t0)
    cv2.putText(vis, f"{fps:.1f} fps @ {SIZE[0]}x{SIZE[1]}", (10, SIZE[1] - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    writer.write(vis)
    if a.show:
        cv2.imshow("hasil", vis)
        if cv2.waitKey(1) & 0xFF == 27:
            break
writer.release()

# ---------- 3. ringkasan ----------
if not rows:
    raise SystemExit("tidak ada frame yang berhasil diukur: cek --min-area, latar, atau pencahayaan")
keys = sorted({k for r in rows for k in r})
with open(a.out + ".csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys)
    w.writeheader()
    w.writerows(rows)
print(f"\n{len(rows)} frame terukur, {fps:.1f} fps @ {SIZE[0]}x{SIZE[1]}")
if n_cut > 0.5 * len(rows):
    print("PERINGATAN: badan terpotong di tepi bawah frame -> 'tinggi_subjek' BUKAN tinggi badan penuh.\n"
          "            Pakai --pick untuk mengukur segmen tubuh yang terlihat.")
for k in keys:
    if k == "frame":
        continue
    v = np.array([r[k] for r in rows if k in r])
    print(f"{k:15s}: median {np.median(v):7.2f}  mean {v.mean():7.2f}  std {v.std():5.2f}  (n={len(v)})")
print(f"video hasil: {a.out}.mp4 | data: {a.out}.csv")