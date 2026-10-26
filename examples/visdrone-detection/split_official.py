import os
# 按官方 VisDrone val 文件清单（548 张）重组为 yolo-official/{train,val}
# 清单来源：官方发布的 VisDrone2019-DET-val 文件名列表
SRC_IMG = r"yolo/images"; SRC_LBL = r"yolo/labels"; DST = r"yolo-official"
val = set(open("val-list.txt").read().split())
for s in ("train", "val"):
    os.makedirs(f"{DST}/images/{s}", exist_ok=True); os.makedirs(f"{DST}/labels/{s}", exist_ok=True)
for pool in ("train", "val"):
    for f in os.listdir(f"{SRC_LBL}/{pool}"):
        stem = f[:-4]; split = "val" if stem in val else "train"
        for src, sub, ext in ((f"{SRC_LBL}/{pool}/{f}", "labels", ".txt"), (f"{SRC_IMG}/{pool}/{stem}.jpg", "images", ".jpg")):
            dst = f"{DST}/{sub}/{split}/{stem}{ext}"
            if not os.path.exists(dst): os.link(src, dst)
print("done")
