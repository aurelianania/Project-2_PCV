import cv2, sys

cap = cv2.VideoCapture(sys.argv[1])
print("ukuran frame:", int(cap.get(3)), "x", int(cap.get(4)),
      "| jumlah frame:", int(cap.get(7)), "| fps:", cap.get(5))
cap.set(cv2.CAP_PROP_POS_FRAMES, 30)
ok, f = cap.read()
if ok:
    cv2.imwrite("cek_frame.png", f)
    print("frame ke-30 tersimpan di cek_frame.png")
else:
    print("frame ke-30 tidak terbaca")