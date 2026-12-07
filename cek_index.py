import cv2

caps = {}
for i in (0, 1, 2):
    c = cv2.VideoCapture(i, cv2.CAP_DSHOW)
    c.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    c.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    c.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if c.isOpened():
        caps[i] = c

while True:
    for i, c in caps.items():
        ok, f = c.read()
        if ok:
            f = cv2.resize(f, None, fx=0.5, fy=0.5)
            cv2.putText(f, f"INDEX {i}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
            cv2.imshow(f"index {i}", f)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break