"""Ambil pasangan gambar chessboard. 's' = simpan, 'q' = keluar."""
import glob, os
import cv2
from common import *

os.makedirs(CALIB_DIR, exist_ok=True)
capL, capR = open_cameras()
n = len(glob.glob(os.path.join(CALIB_DIR, "L_*.png")))
print("Variasikan jarak, posisi (tengah/pojok), dan kemiringan papan. Target 25-40 pasang.")
while True:
    l, r = read_pair(capL, capR)
    if l is None:
        break
    okl, _ = find_corners(cv2.cvtColor(l, cv2.COLOR_BGR2GRAY), fast=True)
    okr, _ = find_corners(cv2.cvtColor(r, cv2.COLOR_BGR2GRAY), fast=True)
    vis = cv2.hconcat([l, r])
    vis = cv2.resize(vis, None, fx=0.5, fy=0.5)
    col = (0, 255, 0) if (okl and okr) else (0, 0, 255)
    cv2.putText(vis, f"tersimpan: {n}  L:{okl} R:{okr}  [s]impan [q]uit", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2)
    cv2.imshow("kalibrasi", vis)
    k = cv2.waitKey(1) & 0xFF
    if k == ord("q"):
        break
    if k == ord("s"):
        gl, gr = cv2.cvtColor(l, cv2.COLOR_BGR2GRAY), cv2.cvtColor(r, cv2.COLOR_BGR2GRAY)
        if find_corners(gl)[0] and find_corners(gr)[0]:
            cv2.imwrite(os.path.join(CALIB_DIR, f"L_{n:02d}.png"), l)
            cv2.imwrite(os.path.join(CALIB_DIR, f"R_{n:02d}.png"), r)
            n += 1
            print("simpan pasangan", n)
        else:
            print("papan belum terdeteksi penuh di KEDUA kamera -> tidak disimpan")
capL.release(); capR.release(); cv2.destroyAllWindows()
