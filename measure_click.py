"""JALUR CADANGAN: ukur lewat klik mouse (tanpa segmentasi otomatis). Pasti menghasilkan angka.
python measure_click.py --video orang_2m.mp4 --swap --frame 150
Urutan klik (6 titik) pada frame kiri-rectified:
 1 ubun-ubun | 2 titik bawah tubuh yg jelas
 3 sisi KIRI objek | 4 sisi KANAN objek   (lebar)
 5 sisi ATAS objek | 6 sisi BAWAH objek   (tinggi)"""
import argparse
import cv2, numpy as np
from common import *

ap = argparse.ArgumentParser()
ap.add_argument("--video", required=True)
ap.add_argument("--swap", action="store_true")
ap.add_argument("--frame", type=int, default=150, help="frame awal (orang & objek sudah diam di tempat)")
ap.add_argument("--n", type=int, default=15, help="jumlah frame yang dirata-rata")
ap.add_argument("--points", help='"u1 v1 ... u6 v6" (pakai ulang klik sebelumnya)')
ap.add_argument("--out", default="hasil_klik")
a = ap.parse_args()

rect = load_rectifier()
P1, B, SIZE = rect["P1"], rect["B"], rect["size"]
sgbm = cv2.StereoSGBM_create(minDisparity=0, numDisparities=128, blockSize=5, P1=8 * 3 * 25, P2=32 * 3 * 25,
                             uniquenessRatio=10, speckleWindowSize=100, speckleRange=2, disp12MaxDiff=1)


def get_pair(cap):
    ok, f = cap.read()
    if not ok:
        return None, None
    l, r = split_sbs(f)
    if a.swap:
        l, r = r, l
    return rectify(rect, l, r)


cap = cv2.VideoCapture(a.video)
cap.set(cv2.CAP_PROP_POS_FRAMES, a.frame)
rl0, _ = get_pair(cap)
assert rl0 is not None, "frame tidak terbaca"

names = ["ubun-ubun", "titik bawah tubuh", "objek KIRI", "objek KANAN", "objek ATAS", "objek BAWAH"]
if a.points:
    v = [int(x) for x in a.points.split()]
    pts = [(v[i], v[i + 1]) for i in range(0, 12, 2)]
else:
    s, pts = 0.8, []
    show = cv2.resize(rl0, None, fx=s, fy=s)

    def click(e, x, y, *_):
        if e == cv2.EVENT_LBUTTONDOWN and len(pts) < 6:
            pts.append((int(x / s), int(y / s)))

    cv2.namedWindow("klik"); cv2.setMouseCallback("klik", click)
    while True:
        vis = show.copy()
        for (u, v_) in pts:
            cv2.circle(vis, (int(u * s), int(v_ * s)), 5, (0, 0, 255), -1)
        msg = f"klik {len(pts)+1}/6: {names[len(pts)]}" if len(pts) < 6 else "ENTER = lanjut, r = ulang"
        cv2.putText(vis, msg, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow("klik", vis)
        k = cv2.waitKey(20) & 0xFF
        if k == 13 and len(pts) == 6:
            break
        if k == ord("r"):
            pts.clear()
    cv2.destroyWindow("klik")
    print('klik tersimpan, pakai ulang: --points "' + " ".join(f"{u} {v_}" for u, v_ in pts) + '"')


def p3(u, v, disp, r=8):
    h, w = disp.shape
    u, v = int(np.clip(u, 0, w - 1)), int(np.clip(v, 0, h - 1))
    win = disp[max(0, v - r):v + r + 1, max(0, u - r):u + r + 1]
    vals = win[win > 1.0]
    return backproject(u, v, float(np.median(vals)), P1, B) if vals.size >= 5 else None


cap.set(cv2.CAP_PROP_POS_FRAMES, a.frame)
res = {k: [] for k in ["jarak (cm)", "segmen tubuh (cm)", "objek lebar (cm)", "objek tinggi (cm)"]}
for _ in range(a.n):
    rl, rr = get_pair(cap)
    if rl is None:
        break
    for __ in range(2):          # lompat 3 frame agar noise tidak identik
        cap.read()
    disp = sgbm.compute(cv2.cvtColor(rl, cv2.COLOR_BGR2GRAY), cv2.cvtColor(rr, cv2.COLOR_BGR2GRAY)).astype(np.float32) / 16
    P = [p3(u, v, disp) for u, v in pts]
    if any(p is None for p in P):
        continue
    res["jarak (cm)"].append(P[0][2])
    res["segmen tubuh (cm)"].append(np.linalg.norm(P[0] - P[1]))
    res["objek lebar (cm)"].append(np.linalg.norm(P[2] - P[3]))
    res["objek tinggi (cm)"].append(np.linalg.norm(P[4] - P[5]))

print(f"\nbaseline {B:.2f} cm, f {P1[0,0]:.0f} px, {len(res['jarak (cm)'])} frame valid")
if not res["jarak (cm)"]:
    raise SystemExit("disparity tidak valid di titik yang diklik (area polos?). Klik ulang di area bertekstur.")
for k, v in res.items():
    v = np.array(v)
    print(f"{k:20s}: median {np.median(v):7.2f}  mean {v.mean():7.2f}  std {v.std():5.2f}")
vis = rl0.copy()
for i, (u, v_) in enumerate(pts):
    cv2.circle(vis, (u, v_), 6, (0, 0, 255), -1)
    cv2.putText(vis, names[i], (u + 8, v_), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
cv2.imwrite(a.out + ".png", vis)
print("gambar titik tersimpan:", a.out + ".png")