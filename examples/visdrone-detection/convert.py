import os, glob
from PIL import Image

SRC = r"D:\Users\13336\Desktop\个人网站\visdrone\cache\datasets\hetorex\visdrone\versions\1\VisDrone"
DST = r"D:\Users\13336\Desktop\个人网站\visdrone\yolo"
# VisDrone 类别 1-10（0=忽略区域 11=其他）
NAMES = ["pedestrian","people","bicycle","car","van","truck","tricycle","awning-tricycle","bus","motor"]
for s in ("train","val"):
    os.makedirs(f"{DST}\images\{s}", exist_ok=True)
    os.makedirs(f"{DST}\labels\{s}", exist_ok=True)

jpgs = sorted(glob.glob(os.path.join(SRC, "images", "*.jpg")))
n_train = int(len(jpgs)*0.9)
stat = {s:0 for s in ("train","val")}
for i, jp in enumerate(jpgs):
    split = "train" if i < n_train else "val"
    ap = os.path.join(SRC, "annotations", os.path.basename(jp).replace(".jpg",".txt"))
    W, H = Image.open(jp).size
    lines = []
    if os.path.exists(ap):
        for ln in open(ap):
            p = ln.strip().split(",")
            if len(p) < 6: continue
            x,y,w,h,score,cat = int(p[0]),int(p[1]),int(p[2]),int(p[3]),int(p[4]),int(p[5])
            if score==0 or cat<1 or cat>10 or w<2 or h<2: continue
            cx, cy = (x+w/2)/W, (y+h/2)/H
            lines.append(f"{cat-1} {cx:.6f} {cy:.6f} {w/W:.6f} {h/H:.6f}")
    stem = os.path.basename(jp)[:-4]
    open(f"{DST}\labels\{split}\{stem}.txt","w").write("\n".join(lines))
    os.link(jp, f"{DST}\images\{split}\{os.path.basename(jp)}") if not os.path.exists(f"{DST}\images\{split}\{os.path.basename(jp)}") else None
    stat[split]+=1
open(f"{DST}\data.yaml","w",encoding="utf-8").write(
    "path: " + DST.replace("\\","/") + "\ntrain: images/train\nval: images/val\nnc: 10\nnames: [" + ", ".join(NAMES) + "]\n")
print("done", stat)
