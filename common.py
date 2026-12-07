"""Konfigurasi & fungsi bersama. EDIT BAGIAN KONFIGURASI sesuai alat Anda."""
import cv2
import numpy as np

# ===================== KONFIGURASI (edit!) =====================
NX, NY = 9, 6            # jumlah INNER CORNERS (bukan jumlah kotak). Papan 9x6 kotak -> 8x5
SQUARE_CM = 2.5          # ukuran 1 kotak (cm), ukur dengan penggaris
CAM_LEFT, CAM_RIGHT = 1, 2   # index device; cek mana yang kiri (tutup lensa & lihat)
FRAME_W, FRAME_H = 1280, 720 # resolusi PER KAMERA. Jangan diubah setelah kalibrasi!
CALIB_DIR = "calib_images"
CALIB_FILE = "calib.npz"
# ===============================================================


def open_cameras(idl=CAM_LEFT, idr=CAM_RIGHT, w=FRAME_W, h=FRAME_H):
    caps = []
    for i in (idl, idr):
        c = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        c.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        c.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        c.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        c.set(cv2.CAP_PROP_AUTOFOCUS, 0)  # autofocus HARUS mati (fokus berubah = kalibrasi rusak)
        if not c.isOpened():
            raise IOError(f"kamera {i} tidak bisa dibuka")
        caps.append(c)
    return caps


def read_pair(capL, capR):
    """grab() kedua kamera dulu, baru retrieve() -> selisih waktu sekecil mungkin."""
    if not (capL.grab() and capR.grab()):
        return None, None
    _, l = capL.retrieve()
    _, r = capR.retrieve()
    return l, r


def split_sbs(frame):
    """Untuk video side-by-side: kiri | kanan."""
    w = frame.shape[1]
    return frame[:, : w // 2], frame[:, w // 2:]


def find_corners(gray, fast=False):
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
    if fast:
        flags += cv2.CALIB_CB_FAST_CHECK
    ok, c = cv2.findChessboardCorners(gray, (NX, NY), flags)
    if ok and not fast:
        c = cv2.cornerSubPix(gray, c, (11, 11), (-1, -1),
                             (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001))
    return ok, c


def board_points():
    objp = np.zeros((NX * NY, 3), np.float32)
    objp[:, :2] = np.mgrid[0:NX, 0:NY].T.reshape(-1, 2) * SQUARE_CM
    return objp


def backproject(u, v, d, P1, baseline):
    """Piksel rectified (u,v) + disparity d -> (X,Y,Z) cm di sistem kamera kiri-rectified.
    Z = f*B/d ; X = (u-cx)*Z/f ; Y = (v-cy)*Z/f"""
    f, cx, cy = P1[0, 0], P1[0, 2], P1[1, 2]
    Z = f * baseline / d
    return np.array([(u - cx) * Z / f, (v - cy) * Z / f, Z])


def load_rectifier(path=CALIB_FILE):
    c = np.load(path)
    size = (int(c["size"][0]), int(c["size"][1]))
    mapL = cv2.initUndistortRectifyMap(c["KL"], c["distL"], c["R1"], c["P1"], size, cv2.CV_32FC1)
    mapR = cv2.initUndistortRectifyMap(c["KR"], c["distR"], c["R2"], c["P2"], size, cv2.CV_32FC1)
    P1, P2 = c["P1"], c["P2"]
    B = float(-P2[0, 3] / P2[0, 0])      # baseline (cm) dari matriks proyeksi rectified
    return dict(mapL=mapL, mapR=mapR, P1=P1, B=B, size=size)


def rectify(rect, l, r):
    rl = cv2.remap(l, rect["mapL"][0], rect["mapL"][1], cv2.INTER_LINEAR)
    rr = cv2.remap(r, rect["mapR"][0], rect["mapR"][1], cv2.INTER_LINEAR)
    return rl, rr
