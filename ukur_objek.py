"""Select objek (drag kotak) + klik 2 titik tubuh -> program MELACAK & MENGUKUR tiap frame
-> video hasil (angka di panel samping) + summary di terminal.
python ukur_objek.py --video orang_2m.mp4 --swap --frame 510 --body --manual 10.8 10 --manual-body 60
 --frame        : frame awal (objek & badan terlihat jelas saat memilih)
 --max-frames   : batasi jumlah frame (0 = sampai video habis)
 --body         : ukur tinggi badan (klik ubun-ubun lalu ujung baju); --body-points "u1 v1 u2 v2" utk pakai ulang
 --manual       : ukuran asli objek (sisi panjang, sisi pendek) ; --manual-body : tinggi badan asli (cm)
 --roi          : lewati jendela pemilihan objek: "x y w h" (koordinat frame kiri-rectified)"""
import argparse, csv, time
from collections import deque
import cv2, numpy as np
from common import *

ap = argparse.ArgumentParser()
ap.add_argument("--video", required=True)
ap.add_argument("--swap", action="store_true")
ap.add_argument("--frame", type=int, default=150)
ap.add_argument("--max-frames", type=int, default=0)
ap.add_argument("--measure-every", type=int, default=2, help="hitung disparity tiap N frame (pelacakan tetap tiap frame)")
ap.add_argument("--body", action="store_true", help="ukur tinggi badan ubun-ubun -> ujung baju")
ap.add_argument("--body-points", help='"u1 v1 u2 v2" titik ubun-ubun & ujung baju (pakai ulang)')
ap.add_argument("--manual", type=float, nargs="*", default=[])
ap.add_argument("--manual-body", type=float)
ap.add_argument("--roi", type=int, nargs="*", default=[])
ap.add_argument("--calib", default=CALIB_FILE)
ap.add_argument("--out", default="hasil_objek")
ap.add_argument("--show", action="store_true")
a = ap.parse_args()

rect = load_rectifier(a.calib)
P1, B, SIZE = rect["P1"], rect["B"], rect["size"]
W, H = SIZE
PW = 400                                   # lebar panel hasil di sisi kanan video
NUMD = 96
se5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
se9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
se31 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
sgbm = cv2.StereoSGBM_create(minDisparity=0, numDisparities=NUMD, blockSize=5, P1=8 * 3 * 25, P2=32 * 3 * 25,
                             uniquenessRatio=10, speckleWindowSize=100, speckleRange=2, disp12MaxDiff=1)
LK = dict(winSize=(31, 31), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))
cap = cv2.VideoCapture(a.video)
fps_src = cap.get(cv2.CAP_PROP_FPS) or 30.0
COLORS = [(0, 255, 0), (255, 128, 0), (0, 200, 255), (255, 0, 255)]
BODY_COL = (0, 255, 255)


def read_pair():
    ok, f = cap.read()
    if not ok:
        return None
    l, r = split_sbs(f)
    if a.swap:
        l, r = r, l
    if (l.shape[1], l.shape[0]) != SIZE:
        raise SystemExit(f"resolusi video {l.shape[1]}x{l.shape[0]} != kalibrasi {SIZE}")
    return rectify(rect, l, r)


def largest_cc(m, min_area=50):
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n <= 1:
        return None, 0
    i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    if st[i, cv2.CC_STAT_AREA] < min_area:
        return None, 0
    return (lab == i).astype(np.uint8) * 255, int(st[i, cv2.CC_STAT_AREA])


def band(x0, x1, y0, y1):
    """Batas pita sempit untuk disparity (jauh lebih cepat daripada seluruh frame)."""
    cx0, cx1 = max(0, x0 - (NUMD + 14)), min(W, x1 + 10)
    cx1 = max(cx1, min(W, cx0 + NUMD + 64))
    return cx0, cx1, max(0, y0 - 30), min(H, y1 + 30)


def disparity(rl, rr, cx0, cx1, cy0, cy1):
    gl = cv2.cvtColor(rl[cy0:cy1, cx0:cx1], cv2.COLOR_BGR2GRAY)
    gr = cv2.cvtColor(rr[cy0:cy1, cx0:cx1], cv2.COLOR_BGR2GRAY)
    return sgbm.compute(gl, gr).astype(np.float32) / 16.0


# ---------------- OBJEK ----------------
def init_mask(img, roi):
    x, y, w, h = roi
    if w < 10 or h < 10:
        return None
    pad = 25
    x0, y0, x1, y1 = max(0, x - pad), max(0, y - pad), min(W, x + w + pad), min(H, y + h + pad)
    crop = img[y0:y1, x0:x1]
    m = np.zeros(crop.shape[:2], np.uint8)
    cv2.grabCut(crop, m, (x - x0, y - y0, w, h), np.zeros((1, 65)), np.zeros((1, 65)), 6, cv2.GC_INIT_WITH_RECT)
    fg = ((m == cv2.GC_FGD) | (m == cv2.GC_PR_FGD)).astype(np.uint8) * 255
    fg = cv2.morphologyEx(cv2.morphologyEx(fg, cv2.MORPH_OPEN, se5), cv2.MORPH_CLOSE, se5)
    fg, _ = largest_cc(fg)
    if fg is None:
        return None
    full = np.zeros((H, W), np.uint8)
    full[y0:y1, x0:x1] = fg
    return full


def track_obj(img, o):
    pm = o["mask"]
    x, y, w, h = cv2.boundingRect(pm)
    mg = 45
    x0, y0, x1, y1 = max(0, x - mg), max(0, y - mg), min(W, x + w + mg), min(H, y + h + mg)
    crop, p = img[y0:y1, x0:x1], pm[y0:y1, x0:x1]
    gc = np.full(p.shape, cv2.GC_BGD, np.uint8)
    gc[cv2.dilate(p, se31) > 0] = cv2.GC_PR_BGD
    gc[p > 0] = cv2.GC_PR_FGD
    gc[cv2.erode(p, se9) > 0] = cv2.GC_FGD
    try:
        cv2.grabCut(crop, gc, None, np.zeros((1, 65)), np.zeros((1, 65)), 3, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return False
    new = ((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)).astype(np.uint8) * 255
    new = cv2.morphologyEx(cv2.morphologyEx(new, cv2.MORPH_OPEN, se5), cv2.MORPH_CLOSE, se5)
    new, area = largest_cc(new)
    if new is None or not (0.6 * o["area0"] <= area <= 1.6 * o["area0"]):
        return False
    full = np.zeros((H, W), np.uint8)
    full[y0:y1, x0:x1] = new
    o["mask"] = full
    return True


def measure_obj(o, rl, rr):
    pm = o["mask"]
    x, y, w, h = cv2.boundingRect(pm)
    cx0, cx1, cy0, cy1 = band(x, x + w, y, y + h)
    disp = disparity(rl, rr, cx0, cx1, cy0, cy1)
    sub = cv2.erode(pm, se5, iterations=3)[cy0:cy1, cx0:cx1]
    vals = disp[(sub > 0) & (disp > 1.0)]
    if vals.size < 30:
        return None
    d = float(np.median(vals))                       # asumsi: sisi depan objek ~ tegak lurus kamera
    cnt = max(cv2.findContours(pm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea)
    box = cv2.boxPoints(cv2.minAreaRect(cnt))
    Pp = [backproject(u, v, d, P1, B) for u, v in box]
    e = [np.linalg.norm(Pp[0] - Pp[1]), np.linalg.norm(Pp[1] - Pp[2])]
    hz = abs(box[1][0] - box[0][0]) >= abs(box[1][1] - box[0][1])
    lebar, tinggi = (e[0], e[1]) if hz else (e[1], e[0])
    return dict(panjang=max(e), pendek=min(e), lebar=lebar, tinggi=tinggi, jarak=float(Pp[0][2]))


# ---------------- BADAN (2 titik dilacak dengan Lucas-Kanade) ----------------
def track_body(prev_gray, gray, b):
    p0 = b["p"].reshape(-1, 1, 2).astype(np.float32)
    p1, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, p0, None, **LK)
    p0r, st2, _ = cv2.calcOpticalFlowPyrLK(gray, prev_gray, p1, None, **LK)      # cek maju-mundur
    err = np.linalg.norm((p0 - p0r).reshape(-1, 2), axis=1)
    good = (st.ravel() == 1) & (st2.ravel() == 1) & (err < 1.5)
    new = b["p"].copy()
    new[good] = p1.reshape(-1, 2)[good]
    new[:, 0] = np.clip(new[:, 0], 0, W - 1); new[:, 1] = np.clip(new[:, 1], 0, H - 1)
    b["p"] = new
    return bool(good.all())


def measure_body(b, rl, rr):
    (u1, v1), (u2, v2) = b["p"]
    xc, y0, y1 = int((u1 + u2) / 2), int(min(v1, v2)), int(max(v1, v2))
    for hw in (25, 60):                                      # jalur vertikal di antara 2 titik (badan)
        cx0, cx1, cy0, cy1 = band(xc - hw, xc + hw, y0, y1)
        disp = disparity(rl, rr, cx0, cx1, cy0, cy1)
        sx0, sx1 = max(0, xc - hw) - cx0, min(W, xc + hw) - cx0
        reg = disp[max(0, y0 - cy0):y1 - cy0, sx0:sx1]
        vals = reg[reg > 1.0]
        if vals.size >= 200:
            d = float(np.median(vals))                       # 1 kedalaman badan (badan menghadap kamera)
            Pa, Pb = backproject(u1, v1, d, P1, B), backproject(u2, v2, d, P1, B)
            return dict(tinggi_badan=float(np.linalg.norm(Pa - Pb)), jarak=float(Pa[2]))
    return None


# ---------------- pemilihan awal ----------------
cap.set(cv2.CAP_PROP_POS_FRAMES, a.frame)
first = read_pair()
assert first is not None, "frame awal tidak terbaca"
rl0 = first[0]
S = 0.8
if a.roi:
    rois = [tuple(a.roi[i:i + 4]) for i in range(0, len(a.roi), 4)]
else:
    print("OBJEK: drag kotak PAS di sekeliling objek. SPASI/ENTER = konfirmasi | ESC = selesai memilih")
    sel = cv2.selectROIs("pilih objek", cv2.resize(rl0, None, fx=S, fy=S), showCrosshair=False)
    cv2.destroyAllWindows()
    rois = [tuple(int(v / S) for v in r) for r in sel]
    print('roi tersimpan, pakai ulang: --roi ' + " ".join(str(v) for r in rois for v in r))

body = None
if a.body or a.body_points:
    if a.body_points:
        v = [int(x) for x in a.body_points.split()]
        bp = [(v[0], v[1]), (v[2], v[3])]
    else:
        bp = []

        def click(e, x, y, *_):
            if e == cv2.EVENT_LBUTTONDOWN and len(bp) < 2:
                bp.append((int(x / S), int(y / S)))

        cv2.namedWindow("titik badan"); cv2.setMouseCallback("titik badan", click)
        print("BADAN: klik 1 = UBUN-UBUN, klik 2 = UJUNG BAJU. ENTER = lanjut, r = ulang")
        sm = cv2.resize(rl0, None, fx=S, fy=S)
        while True:
            vis0 = sm.copy()
            for (u, v_) in bp:
                cv2.circle(vis0, (int(u * S), int(v_ * S)), 5, (0, 255, 255), -1)
            msg = ["klik 1: UBUN-UBUN", "klik 2: UJUNG BAJU", "ENTER = lanjut | r = ulang"][min(len(bp), 2)]
            cv2.putText(vis0, msg, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.imshow("titik badan", vis0)
            k = cv2.waitKey(20) & 0xFF
            if k == 13 and len(bp) == 2:
                break
            if k == ord("r"):
                bp.clear()
        cv2.destroyAllWindows()
        print(f'titik badan tersimpan, pakai ulang: --body-points "{bp[0][0]} {bp[0][1]} {bp[1][0]} {bp[1][1]}"')
    body = dict(p=np.array(bp, np.float32), hist=deque(maxlen=7), rows=[], lost=0)

objs = []
for i, roi in enumerate(rois):
    m = init_mask(rl0, roi)
    if m is None:
        print(f"objek {i+1}: segmentasi awal gagal, drag ulang lebih pas")
        continue
    objs.append(dict(id=i + 1, mask=m, area0=int(np.count_nonzero(m)), hist=deque(maxlen=7), rows=[],
                     lost=0, color=COLORS[i % len(COLORS)]))
if not objs and body is None:
    raise SystemExit("tidak ada objek maupun badan yang dipilih")
print(f"{len(objs)} objek{' + tinggi badan' if body else ''} dilacak. Memproses video (progres tiap 60 frame)...")


# ---------------- panel hasil ----------------
def med(hist, k):
    return float(np.median([h[k] for h in hist]))


def draw_panel(n, fps):
    p = np.full((H, PW, 3), 28, np.uint8)
    y = 36
    put = lambda t, col=(255, 255, 255), sc=0.65, dy=30: (cv2.putText(p, t, (16, put.y), cv2.FONT_HERSHEY_SIMPLEX, sc, col, 2 if sc > 0.6 else 1),
                                                           setattr(put, "y", put.y + dy))
    put.y = y
    put("HASIL PENGUKURAN", (255, 255, 255), 0.8, 36)
    put(f"frame {a.frame + n - 1}  |  {fps:.1f} fps", (180, 180, 180), 0.55, 26)
    put(f"resolusi proses {W}x{H}", (180, 180, 180), 0.55, 36)
    if body is not None:
        put("TINGGI BADAN", BODY_COL, 0.7, 26)
        put("(ubun-ubun -> ujung baju)", (180, 180, 180), 0.5, 30)
        if body["hist"]:
            put(f"{med(body['hist'], 'tinggi_badan'):.1f} cm", (255, 255, 255), 1.0, 40)
            put(f"jarak {med(body['hist'], 'jarak'):.0f} cm", (200, 200, 200), 0.55, 40)
        else:
            put("belum terukur", (150, 150, 150), 0.6, 40)
        if body["lost"]:
            put("[titik badan kurang pasti]", (0, 0, 255), 0.5, 30)
    for o in objs:
        put(f"OBJEK #{o['id']}", o["color"], 0.7, 28)
        if o["hist"]:
            put(f"panjang : {med(o['hist'], 'panjang'):.1f} cm", (255, 255, 255), 0.75, 32)
            put(f"pendek  : {med(o['hist'], 'pendek'):.1f} cm", (255, 255, 255), 0.75, 32)
            put(f"jarak {med(o['hist'], 'jarak'):.0f} cm", (200, 200, 200), 0.55, 36)
        else:
            put("belum terukur", (150, 150, 150), 0.6, 36)
        if o["lost"]:
            put("[TRACK LOST]", (0, 0, 255), 0.6, 30)
    return p


# ---------------- loop utama ----------------
cap.set(cv2.CAP_PROP_POS_FRAMES, a.frame)
writer = cv2.VideoWriter(a.out + ".mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps_src, (W + PW, H))
n, t0, prev_gray = 0, time.time(), None
while True:
    pair = read_pair()
    if pair is None:
        break
    n += 1
    if a.max_frames and n > a.max_frames:
        break
    rl, rr = pair
    gray = cv2.cvtColor(rl, cv2.COLOR_BGR2GRAY)
    vis = rl.copy()
    do_measure = (n == 1 or n % a.measure_every == 0)
    if body is not None:
        ok = True if prev_gray is None else track_body(prev_gray, gray, body)
        body["lost"] = 0 if ok else body["lost"] + 1
        if do_measure:
            r = measure_body(body, rl, rr)
            if r:
                body["hist"].append(r)
                body["rows"].append(dict(frame=a.frame + n - 1, obj="badan", **r))
        p1_, p2_ = [tuple(int(round(c)) for c in q) for q in body["p"]]
        cv2.line(vis, p1_, p2_, BODY_COL, 2)
        cv2.circle(vis, p1_, 6, (0, 0, 255), -1)
        cv2.circle(vis, p2_, 6, (0, 0, 255), -1)
    for o in objs:
        ok = True if n == 1 else track_obj(rl, o)
        o["lost"] = 0 if ok else o["lost"] + 1
        if do_measure and ok:
            r = measure_obj(o, rl, rr)
            if r:
                o["hist"].append(r)
                o["rows"].append(dict(frame=a.frame + n - 1, obj=o["id"], **r))
        cnt = max(cv2.findContours(o["mask"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea)
        col = o["color"] if ok else (0, 0, 255)
        cv2.drawContours(vis, [cnt], -1, col, 2)
        bx, by, _, _ = cv2.boundingRect(cnt)
        cv2.putText(vis, f"#{o['id']}", (bx, max(20, by - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
    prev_gray = gray
    fps = n / (time.time() - t0)
    canvas = np.hstack([vis, draw_panel(n, fps)])
    writer.write(canvas)
    if a.show:
        cv2.imshow("hasil", canvas)
        if cv2.waitKey(1) & 0xFF == 27:
            break
    if n % 60 == 0:
        print(f"  {n} frame | {fps:.1f} fps | terukur: objek {[len(o['rows']) for o in objs]}"
              f"{' badan ' + str(len(body['rows'])) if body else ''}", flush=True)
writer.release()

# ---------------- summary ----------------
rows = [r for o in objs for r in o["rows"]] + (body["rows"] if body else [])
if rows:
    keys = ["frame", "obj"] + sorted({k for r in rows for k in r} - {"frame", "obj"})
    with open(a.out + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
print("\n" + "=" * 66)
print(f"SUMMARY | baseline {B:.2f} cm | f {P1[0,0]:.0f} px | {n} frame diproses | {fps:.1f} fps @ {W}x{H}")
print("=" * 66)


def line(nama, v):
    v = np.array(v)
    print(f"  {nama:20s}: median {np.median(v):7.2f} | mean {v.mean():7.2f} | std {v.std():5.2f} | "
          f"min {v.min():7.2f} | max {v.max():7.2f} cm")


if body is not None:
    print("TINGGI BADAN (ubun-ubun -> ujung baju)")
    if body["rows"]:
        print(f"  terukur {len(body['rows'])} kali")
        line("tinggi badan", [r["tinggi_badan"] for r in body["rows"]])
        line("jarak dari kamera", [r["jarak"] for r in body["rows"]])
        if a.manual_body:
            m_ = float(np.median([r["tinggi_badan"] for r in body["rows"]]))
            print(f"  vs manual {a.manual_body:.2f} -> error {m_ - a.manual_body:+.2f} cm "
                  f"({abs(m_ - a.manual_body) / a.manual_body * 100:.1f}%)")
    else:
        print("  tidak ada frame terukur (badan/baju terlalu polos -> disparity kosong)")
for o in objs:
    if not o["rows"]:
        print(f"OBJEK #{o['id']}: tidak ada frame yang terukur (disparity tidak valid / objek terlalu polos)")
        continue
    print(f"OBJEK #{o['id']}  (terukur {len(o['rows'])} kali, track-lost di frame terakhir: {o['lost']})")
    stat = {}
    for k, nama in (("jarak", "jarak dari kamera"), ("panjang", "sisi panjang"), ("pendek", "sisi pendek"),
                    ("lebar", "lebar (horizontal)"), ("tinggi", "tinggi (vertikal)")):
        vv = [r[k] for r in o["rows"]]
        stat[k] = float(np.median(vv))
        line(nama, vv)
    i = o["id"] - 1
    if len(a.manual) >= 2 * (i + 1):
        for nama, k, man in (("panjang", "panjang", a.manual[2 * i]), ("pendek", "pendek", a.manual[2 * i + 1])):
            print(f"  vs manual {nama:8s}: {man:.2f} -> error {stat[k] - man:+.2f} cm ({abs(stat[k] - man) / man * 100:.1f}%)")
print(f"\nvideo hasil: {a.out}.mp4 | data per frame: {a.out}.csv")