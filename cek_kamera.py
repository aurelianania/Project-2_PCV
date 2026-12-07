import cv2

for i in range(5):
    c = cv2.VideoCapture(i)
    ok, f = c.read()
    if ok:
        print('index', i, 'resolusi', f.shape[1], 'x', f.shape[0])
        cv2.imshow(f'cam {i}', f)
cv2.waitKey(0)