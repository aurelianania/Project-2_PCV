"""Rekam video stereo sebagai SATU file side-by-side (kiri|kanan) -> frame pasti sinkron.
Tekan 'r' mulai/stop rekam, 'q' keluar.
Contoh: python record.py --out latar.mp4   (tanpa orang)
        python record.py --out orang_2m.mp4"""
import argparse
import cv2
from common import *

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--fps", type=float, default=30.0)
a = ap.parse_args()

capL, capR = open_cameras()
out, rec = None, False
while True:
    l, r = read_pair(capL, capR)
    if l is None:
        break
    sbs = cv2.hconcat([l, r])
    if rec:
        if out is None:
            out = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), a.fps,
                                  (sbs.shape[1], sbs.shape[0]))
        out.write(sbs)
    vis = cv2.resize(sbs, None, fx=0.5, fy=0.5)
    cv2.putText(vis, "REC" if rec else "standby ([r] rekam, [q] keluar)", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255) if rec else (0, 255, 0), 2)
    cv2.imshow("rekam", vis)
    k = cv2.waitKey(1) & 0xFF
    if k == ord("r"):
        rec = not rec
    if k == ord("q"):
        break
if out: out.release()
capL.release(); capR.release(); cv2.destroyAllWindows()
