"""SAHI 切片推理评测：官方 val 548 图，640 切片 20% 重叠，COCO mAP"""
import os, json, glob
from PIL import Image
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

BASE = r"D:\Users\13336\Desktop\个人网站\visdrone"
VAL_IMG = os.path.join(BASE, "yolo-official", "images", "val")
VAL_LBL = os.path.join(BASE, "yolo-official", "labels", "val")
WEIGHTS = os.path.join(BASE, "runs", "visdrone_official", "weights", "best.pt")
NAMES = ["pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle", "awning-tricycle", "bus", "motor"]

# 1) GT -> COCO json
images, annotations = [], []
ann_id = 1
for i, lp in enumerate(sorted(glob.glob(os.path.join(VAL_LBL, "*.txt"))), 1):
    stem = os.path.basename(lp)[:-4]
    jp = os.path.join(VAL_IMG, stem + ".jpg")
    W, H = Image.open(jp).size
    images.append({"id": i, "file_name": stem + ".jpg", "width": W, "height": H})
    for ln in open(lp):
        p = ln.split()
        if len(p) != 5:
            continue
        c, cx, cy, w, h = int(p[0]), float(p[1]), float(p[2]), float(p[3]), float(p[4])
        x, y, bw, bh = (cx - w / 2) * W, (cy - h / 2) * H, w * W, h * H
        annotations.append({"id": ann_id, "image_id": i, "category_id": c,
                            "bbox": [x, y, bw, bh], "area": bw * bh, "iscrowd": 0})
        ann_id += 1
gt = {"images": images, "annotations": annotations,
      "categories": [{"id": i, "name": n} for i, n in enumerate(NAMES)]}
json.dump(gt, open(os.path.join(BASE, "gt_coco.json"), "w"))
print(f"GT: {len(images)} images, {len(annotations)} boxes", flush=True)

# 2) SAHI 切片推理
model = AutoDetectionModel.from_pretrained(
    model_type="ultralytics", model_path=WEIGHTS, confidence_threshold=0.001,
    image_size=640, device="cuda:0")
results = []
for i, img in enumerate(images, 1):
    r = get_sliced_prediction(os.path.join(VAL_IMG, img["file_name"]), model,
                              slice_height=640, slice_width=640,
                              overlap_height_ratio=0.2, overlap_width_ratio=0.2, verbose=0)
    for o in r.object_prediction_list:
        x, y, w, h = o.bbox.to_xywh()
        results.append({"image_id": img["id"], "category_id": o.category.id,
                        "bbox": [x, y, w, h], "score": float(o.score.value)})
    if i % 100 == 0:
        print(f"{i}/{len(images)}", flush=True)
print(f"predictions: {len(results)}", flush=True)

# 3) COCO eval
coco = COCO(os.path.join(BASE, "gt_coco.json"))
dt = coco.loadRes(results)
e = COCOeval(coco, dt, "bbox")
e.params.maxDets = [1, 10, 300]  # 航拍密集场景，与 ultralytics val 的 max_det=300 对齐
e.evaluate(); e.accumulate(); e.summarize()
print("SAHI mAP50-95:", round(e.stats[0], 4), "SAHI mAP50:", round(e.stats[1], 4))
json.dump({"map": float(e.stats[0]), "map50": float(e.stats[1])},
          open(os.path.join(BASE, "sahi_result.json"), "w"))
