"""Klik pada objek yang dipegang untuk melihat nilai HSV -> dipakai untuk --hsv di measure.py
python hsv_picker.py --video orang.mp4   ('n' frame berikutnya, 'q' keluar)"""
import argparse
import cv2, numpy as np
from common import *

ap = argparse.ArgumentParser(); ap.add_argument("--video", required=True)
a = ap.parse_args()
cap = cv2.VideoCapture(a.video)
ok, f = cap.read(); img = split_sbs(f)[0]; hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
samples = []

def click(e, x, y, *_):
    if e == cv2.EVENT_LBUTTONDOWN:
        samples.append(hsv[y, x].astype(int)); s = np.array(samples)
        lo = np.maximum(s.min(0) - [10, 50, 50], 0); hi = np.minimum(s.max(0) + [10, 50, 50], [179, 255, 255])
        print(f"HSV={hsv[y,x]}  -> usul: --hsv \"{lo[0]} {lo[1]} {lo[2]} {hi[0]} {hi[1]} {hi[2]}\"")

cv2.namedWindow("klik objek"); cv2.setMouseCallback("klik objek", click)
while True:
    cv2.imshow("klik objek", img)
    k = cv2.waitKey(20) & 0xFF
    if k == ord("q"): break
    if k == ord("n"):
        for _ in range(15): ok, f = cap.read()
        if not ok: break
        img = split_sbs(f)[0]; hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
