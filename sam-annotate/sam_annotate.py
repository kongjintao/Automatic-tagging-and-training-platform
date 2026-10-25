"""SAM 辅助标注工具 —— MobileSAM 点选 / 框选交互式预标注

用法（CLI）:
    python sam_annotate.py --image a.jpg --mode box --bbox 120,80,540,430 [--save out.json]
    python sam_annotate.py --image a.jpg --mode point --point 320,240

输出: 掩码 PNG + 平台兼容的 polygon / bbox 标注 JSON（可直接导入标注平台人工微调）。
作为库 / 服务调用:
    from sam_annotate import SamAnnotator
    ann = SamAnnotator()               # 首次调用加载 MobileSAM（~40MB, 8G 显存即可）
    r = ann.box_prompt(img, 120, 80, 540, 430)   # -> {mask, polygon, bbox, iou_conf}
"""
from __future__ import annotations
import argparse, json, numpy as np
from PIL import Image
from ultralytics import SAM


class SamAnnotator:
    def __init__(self, weights: str = "mobile_sam.pt", device: str = "0"):
        self.model = SAM(weights)
        self.model.to(f"cuda:{device}" if device != "cpu" else "cpu")

    def _run(self, img_path: str, **kw) -> dict:
        r = self.model.predict(source=img_path, device=0, verbose=False, **kw)[0]
        m = r[0].masks.data[0].cpu().numpy() if r[0].masks is not None else np.zeros((1, 1), bool)
        ys, xs = np.nonzero(m)
        if len(xs) == 0:
            return {"mask": None, "polygon": [], "bbox": None}
        bbox = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
        # 轮廓简化为 polygon（每 8 个边界点取 1）
        contour = self._contour(m)
        return {"mask": m, "polygon": contour, "bbox": bbox}

    @staticmethod
    def _contour(mask: np.ndarray) -> list:
        import cv2
        cnts, _ = cv2.findContours((mask * 255).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return []
        pts = max(cnts, key=cv2.contourArea).reshape(-1, 2)
        return pts[:: max(1, len(pts) // 40)].tolist()

    def point_prompt(self, img_path: str, x: int, y: int) -> dict:
        return self._run(img_path, points=[[int(x), int(y)]], labels=[1])

    def box_prompt(self, img_path: str, x0: int, y0: int, x1: int, y1: int) -> dict:
        return self._run(img_path, bboxes=[int(x0), int(y0), int(x1), int(y1)])


def main():
    ap = argparse.ArgumentParser(description="MobileSAM 辅助标注")
    ap.add_argument("--image", required=True)
    ap.add_argument("--mode", choices=["point", "box"], default="box")
    ap.add_argument("--point"), ap.add_argument("--bbox")
    ap.add_argument("--save", default="annotation.json")
    a = ap.parse_args()
    ann = SamAnnotator()
    if a.mode == "point":
        x, y = map(int, a.point.split(","))
        r = ann.point_prompt(a.image, x, y)
    else:
        r = ann.box_prompt(a.image, *map(int, a.bbox.split(",")))
    if r["mask"] is not None:
        Image.fromarray((r["mask"] * 255).astype(np.uint8)).save("mask.png")
    out = {"image": a.image, "mode": a.mode, "bbox": r["bbox"], "polygon": r["polygon"], "n_points": len(r["polygon"])}
    json.dump(out, open(a.save, "w"), ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False)[:400], "\n掩码已存 mask.png")


if __name__ == "__main__":
    main()
