"""Uji matematika pipeline TANPA hardware: simulasi rig stereo -> kalibrasi -> rectify -> Z=fB/d -> ukuran.
python selftest_synthetic.py"""
import cv2, numpy as np
from common import backproject

rng = np.random.default_rng(1)
W, H, f, B = 1280, 720, 900.0, 6.0
K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])
dL = np.array([-0.05, 0.01, 0, 0, 0.0]); dR = np.array([-0.04, 0.02, 0, 0, 0.0])
Rt = cv2.Rodrigues(np.array([0.005, -0.01, 0.003]))[0]
Tt = np.array([-B, 0.05, 0.1])
NX, NY, SQ = 8, 5, 3.0
objp = np.zeros((NX * NY, 3), np.float32); objp[:, :2] = np.mgrid[0:NX, 0:NY].T.reshape(-1, 2) * SQ

obj, pl, pr = [], [], []
while len(obj) < 30:
    rv = rng.uniform(-0.5, 0.5, 3); tv = np.array([rng.uniform(-10, 0), rng.uniform(-5, 2), rng.uniform(60, 110)])
    a, _ = cv2.projectPoints(objp, rv, tv, K, dL)
    Rl = cv2.Rodrigues(rv)[0]
    rvr = cv2.Rodrigues(Rt @ Rl)[0]; tvr = Rt @ tv + Tt
    b, _ = cv2.projectPoints(objp, rvr, tvr, K, dR)
    a += rng.normal(0, 0.2, a.shape); b += rng.normal(0, 0.2, b.shape)
    if all(0 < p[0][0] < W and 0 < p[0][1] < H for p in np.vstack([a, b])):
        obj.append(objp); pl.append(a.astype(np.float32)); pr.append(b.astype(np.float32))

size = (W, H)
_, KL, dl, _, _ = cv2.calibrateCamera(obj, pl, size, None, None)
_, KR, dr, _, _ = cv2.calibrateCamera(obj, pr, size, None, None)
rms, KL, dl, KR, dr, R, T, E, F = cv2.stereoCalibrate(obj, pl, pr, KL, dl, KR, dr, size, flags=cv2.CALIB_FIX_INTRINSIC)
R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(KL, dl, KR, dr, size, R, T, alpha=0)
Bc = -P2[0, 3] / P2[0, 0]
print(f"RMS stereo {rms:.3f} px | baseline hasil {Bc:.3f} cm (benar {B}) | f {P1[0,0]:.1f} (benar {f})")


def pixel_pair(P):
    """titik 3D (sistem kamera kiri) -> piksel rectified kiri & kanan"""
    pL, _ = cv2.projectPoints(P.reshape(1, 3), np.zeros(3), np.zeros(3), K, dL)
    Pr = Rt @ P + Tt
    pR, _ = cv2.projectPoints(Pr.reshape(1, 3), np.zeros(3), np.zeros(3), K, dR)
    ul = cv2.undistortPoints(pL, KL, dl, R=R1, P=P1)[0, 0]
    ur = cv2.undistortPoints(pR, KR, dr, R=R2, P=P2)[0, 0]
    return ul, ur

top, bot = np.array([5.0, -100.0, 250.0]), np.array([5.0, 70.0, 250.0])   # "orang" 170 cm di Z=250
res = []
for P in (top, bot):
    ul, ur = pixel_pair(P)
    d = ul[0] - ur[0]
    res.append(backproject(ul[0], ul[1], d, P1, Bc))
    print(f"  dy (harus ~0) = {ul[1]-ur[1]:+.3f} px | d = {d:.2f} px | Z = {res[-1][2]:.1f} cm (benar 250)")
h = np.linalg.norm(res[0] - res[1])
print(f"tinggi terukur = {h:.2f} cm (benar 170)")
assert abs(h - 170) < 2 and abs(Bc - B) < 0.3, "SELF-TEST GAGAL"
print("SELF-TEST LULUS: rumus Z=fB/d dan back-projection sudah benar.")
