import cv2, time

def buka(i):
    c = cv2.VideoCapture(i, cv2.CAP_DSHOW)
    c.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    c.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    c.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    return c

capL, capR = buka(1), buka(2)   # ganti index sesuai hasil cek_kamera
print("ukuran L:", capL.get(3), capL.get(4), "| R:", capR.get(3), capR.get(4))

n, t0 = 0, time.time()
while True:
    if not (capL.grab() and capR.grab()):
        break
    _, l = capL.retrieve(); _, r = capR.retrieve()
    n += 1
    fps = n / (time.time() - t0)
    vis = cv2.resize(cv2.hconcat([l, r]), None, fx=0.5, fy=0.5)
    cv2.putText(vis, f"{fps:.1f} fps", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("tes", vis)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break