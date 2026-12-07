"""Ukur panjang apa pun dengan KLIK 2 titik (satuan cm). Tiap 2 klik = 1 ukuran.
python ukur_klik.py --video orang_2m.mp4 --swap --frame 150
Tombol: klik 2 titik per ukuran | d / a = maju / mundur 15 frame | u = undo | ENTER = selesai"""
import argparse
import cv2, numpy as np
from common import *

ap = argparse.ArgumentParser()
ap.add_argument("--video", required=True)
ap.add_argument("--swap", action="store_true")
ap.add_argument("--frame", type=int, default=150)
ap.add_argument("--n", type=int, default=15, help="jumlah frame yang dirata-rata")
ap.add_argument("--out", default="ukur_klik")
a = ap.parse_args()

rect = load_rectifier()
P1, B = rect["P1"], rect["B"]
sgbm = cv2.StereoSGBM_create(minDisparity=0, numDisparities=128, blockSize=5, P1=8 * 3 * 25, P2=32 * 3 * 25,
                             uniquenessRatio=10, speckleWindowSize=100, speckleRange=2, disp12MaxDiff=1)
cap = cv2.VideoCapture(a.video)
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))


def pair_at(no):
    cap.set(cv2.CAP_PROP_POS_FRAMES, no)
    ok, f = cap.read()
    if not ok:
        return None, None
    l, r = split_sbs(f)
    if a.swap:
        l, r = r, l
    return rectify(rect, l, r)


# ---------- klik ----------
no = a.frame
rl, _ = pair_at(no)
assert rl is not None, "frame tidak terbaca"
S, pts = 0.8, []


def click(e, x, y, *_):
    if e == cv2.EVENT_LBUTTONDOWN:
        pts.append((int(x / S), int(y / S)))


cv2.namedWindow("klik")
cv2.setMouseCallback("klik", click)
while True:
    vis = cv2.resize(rl, None, fx=S, fy=S)
    for i, (u, v) in enumerate(pts):
        cv2.circle(vis, (int(u * S), int(v * S)), 5, (0, 0, 255), -1)
        if i % 2 == 1:
            cv2.line(vis, (int(pts[i-1][0] * S), int(pts[i-1][1] * S)), (int(u * S), int(v * S)), (0, 255, 0), 2)
    msg = f"frame {no} | ukuran ke-{len(pts)//2 + 1}: klik titik {len(pts) % 2 + 1}/2 | d/a=frame u=undo ENTER=selesai"
    cv2.putText(vis, msg, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
    cv2.imshow("klik", vis)
    k = cv2.waitKey(20) & 0xFF
    if k == 13 and len(pts) >= 2 and len(pts) % 2 == 0:
        break
    if k == ord("u") and pts:
        pts.pop()
    if k in (ord("d"), ord("a")):
        no = int(np.clip(no + (15 if k == ord("d") else -15), 0, total - 1))
        rl, _ = pair_at(no)
cv2.destroyWindow("klik")
segs = [(pts[i], pts[i + 1]) for i in range(0, len(pts), 2)]
print('titik tersimpan:', " ".join(f"{u} {v}" for u, v in pts))

# ---------- hitung ----------
res = [[] for _ in segs]
jarak = [[] for _ in segs]
for j in range(a.n):
    rl, rr = pair_at(no + j * 3)
    if rl is None:
        break
    disp = sgbm.compute(cv2.cvtColor(rl, cv2.COLOR_BGR2GRAY), cv2.cvtColor(rr, cv2.COLOR_BGR2GRAY)).astype(np.float32) / 16
    h, w = disp.shape
    for i, ((u1, v1), (u2, v2)) in enumerate(segs):
        ds = []                           # sampel disparity sepanjang garis antara dua titik
        for t in np.linspace(0.1, 0.9, 17):
            u, v = int(u1 + t * (u2 - u1)), int(v1 + t * (v2 - v1))
            win = disp[max(0, v - 3):v + 4, max(0, u - 3):u + 4]
            ds += list(win[win > 1.0])
        if len(ds) < 10:
            continue
        d = float(np.median(ds))           # asumsi: objek ~ tegak lurus kamera -> 1 disparity untuk 2 titik
        P_a, P_b = backproject(u1, v1, d, P1, B), backproject(u2, v2, d, P1, B)
        res[i].append(np.linalg.norm(P_a - P_b))
        jarak[i].append(P_a[2])

print(f"\nbaseline {B:.2f} cm, f {P1[0,0]:.0f} px, mulai frame {no}")
vis = rl.copy() if rl is not None else pair_at(no)[0]
for i, ((u1, v1), (u2, v2)) in enumerate(segs):
    if not res[i]:
        print(f"ukuran {i+1}: disparity tidak valid (area polos?) -> klik ulang di tepi objek bertekstur")
        continue
    v = np.array(res[i])
    print(f"ukuran {i+1}: median {np.median(v):6.2f} cm | mean {v.mean():6.2f} | std {v.std():4.2f} | "
          f"jarak {np.median(jarak[i]):.0f} cm | n={len(v)} frame")
    cv2.line(vis, (u1, v1), (u2, v2), (0, 255, 0), 2)
    cv2.putText(vis, f"{i+1}: {np.median(v):.1f} cm", ((u1 + u2) // 2, (v1 + v2) // 2 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
cv2.imwrite(a.out + ".png", vis)
print("gambar tersimpan:", a.out + ".png")