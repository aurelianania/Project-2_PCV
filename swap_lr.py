import os, glob
d = "calib_images"
for lp in glob.glob(os.path.join(d, "L_*.png")):
    rp = os.path.join(d, os.path.basename(lp).replace("L_", "R_", 1))
    tmp = lp + ".tmp"
    os.rename(lp, tmp)
    os.rename(rp, lp)
    os.rename(tmp, rp)
print("selesai")