"""Kalibrasi tiap kamera + kalibrasi stereo + rectify -> calib.npz
python calibrate.py [--max-err 0.6]"""
import argparse, glob, os
import cv2, numpy as np
from common import *


def collect(folder):
    objpts, pL, pR, names, size = [], [], [], [], None
    for lp in sorted(glob.glob(os.path.join(folder, "L_*.png"))):
        rp = os.path.join(folder, os.path.basename(lp).replace("L_", "R_", 1))
        gl, gr = cv2.imread(lp, 0), cv2.imread(rp, 0)
        if gl is None or gr is None:
            continue
        size = gl.shape[::-1]
        okl, cl = find_corners(gl)
        okr, cr = find_corners(gr)
        if okl and okr:
            objpts.append(board_points()); pL.append(cl); pR.append(cr); names.append(os.path.basename(lp))
        else:
            print("lewati (papan tak terdeteksi):", os.path.basename(lp))
    return objpts, pL, pR, names, size


def per_image_err(objpts, pts, K, d, rv, tv):
    e = []
    for o, p, r, t in zip(objpts, pts, rv, tv):
        pr, _ = cv2.projectPoints(o, r, t, K, d)
        e.append(np.sqrt(np.mean(np.sum((pr.reshape(-1, 2) - p.reshape(-1, 2)) ** 2, axis=1))))
    return np.array(e)


def run(objpts, pL, pR, size):
    rmsL, KL, dL, rvL, tvL = cv2.calibrateCamera(objpts, pL, size, None, None)
    rmsR, KR, dR, rvR, tvR = cv2.calibrateCamera(objpts, pR, size, None, None)
    eL = per_image_err(objpts, pL, KL, dL, rvL, tvL)
    eR = per_image_err(objpts, pR, KR, dR, rvR, tvR)
    return rmsL, KL, dL, rmsR, KR, dR, np.maximum(eL, eR)


ap = argparse.ArgumentParser()
ap.add_argument("--folder", default=CALIB_DIR)
ap.add_argument("--max-err", type=float, default=0.0, help="buang pasangan dgn error > nilai ini (px)")
a = ap.parse_args()

objpts, pL, pR, names, size = collect(a.folder)
print(f"{len(objpts)} pasangan valid, ukuran gambar {size}")
if len(objpts) < 10:
    raise SystemExit("terlalu sedikit pasangan valid (minimal 10, ideal 25-40)")

rmsL, KL, dL, rmsR, KR, dR, err = run(objpts, pL, pR, size)
if a.max_err > 0:
    keep = err <= a.max_err
    print(f"membuang {np.sum(~keep)} pasangan: {[n for n, k in zip(names, keep) if not k]}")
    objpts = [x for x, k in zip(objpts, keep) if k]
    pL = [x for x, k in zip(pL, keep) if k]; pR = [x for x, k in zip(pR, keep) if k]
    rmsL, KL, dL, rmsR, KR, dR, err = run(objpts, pL, pR, size)

print(f"RMS kiri  : {rmsL:.3f} px\nRMS kanan : {rmsR:.3f} px  (target < 0.5, <1 masih oke)")
print("error terbesar per pasangan:", np.round(np.sort(err)[::-1][:5], 2))

rms, KL, dL, KR, dR, R, T, E, F = cv2.stereoCalibrate(
    objpts, pL, pR, KL, dL, KR, dR, size, flags=cv2.CALIB_FIX_INTRINSIC,
    criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6))
print(f"RMS stereo: {rms:.3f} px")
print(f"|T| (baseline hasil kalibrasi) = {np.linalg.norm(T):.2f} cm  <- bandingkan dengan penggaris pada kamera!")

R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(KL, dL, KR, dR, size, R, T, alpha=0)
print(f"f rectified = {P1[0,0]:.1f} px, baseline rectified = {-P2[0,3]/P2[0,0]:.2f} cm")
np.savez(CALIB_FILE, KL=KL, distL=dL, KR=KR, distR=dR, R=R, T=T, E=E, F=F,
         R1=R1, R2=R2, P1=P1, P2=P2, Q=Q, size=np.array(size),
         rms=np.array([rmsL, rmsR, rms]))
print("tersimpan ->", CALIB_FILE)
