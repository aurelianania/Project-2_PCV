"""Bukti rectification: garis horizontal + rata-rata |y_kiri - y_kanan| sebelum vs sesudah.
python check_rectification.py --video orang.mp4 --frame 30
python check_rectification.py --left calib_images/L_00.png --right calib_images/R_00.png"""
import argparse
import cv2, numpy as np
from common import *

ap = argparse.ArgumentParser()
ap.add_argument("--video"); ap.add_argument("--frame", type=int, default=30)
ap.add_argument("--left"); ap.add_argument("--right")
a = ap.parse_args()

if a.video:
    cap = cv2.VideoCapture(a.video); cap.set(cv2.CAP_PROP_POS_FRAMES, a.frame)
    ok, f = cap.read(); assert ok, "frame tidak terbaca"
    l, r = split_sbs(f)
else:
    l, r = cv2.imread(a.left), cv2.imread(a.right)
rect = load_rectifier()
rl, rr = rectify(rect, l, r)


def mean_dy(a_, b_):
    orb = cv2.ORB_create(3000)
    ga, gb = cv2.cvtColor(a_, cv2.COLOR_BGR2GRAY), cv2.cvtColor(b_, cv2.COLOR_BGR2GRAY)
    ka, da = orb.detectAndCompute(ga, None); kb, db = orb.detectAndCompute(gb, None)
    m = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(da, db)
    m = sorted(m, key=lambda x: x.distance)[:300]
    dy = np.array([abs(ka[x.queryIdx].pt[1] - kb[x.trainIdx].pt[1]) for x in m])
    dy = dy[dy < 50]            # buang pasangan salah yang ekstrem
    return dy.mean(), np.median(dy), len(dy)

for nama, (x, y) in {"SEBELUM rectification": (l, r), "SESUDAH rectification": (rl, rr)}.items():
    mean, med, n = mean_dy(x, y)
    print(f"{nama}: mean|dy|={mean:.2f}px  median={med:.2f}px  (n={n} pasangan)")

for nama, (x, y) in {"before": (l, r), "after": (rl, rr)}.items():
    vis = cv2.hconcat([x, y])
    for yy in range(0, vis.shape[0], 40):
        cv2.line(vis, (0, yy), (vis.shape[1], yy), (0, 255, 0), 1)
    cv2.imwrite(f"rectify_{nama}.png", vis)
print("tersimpan: rectify_before.png, rectify_after.png (masukkan ke README)")
