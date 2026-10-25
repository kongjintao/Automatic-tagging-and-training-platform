from __future__ import annotations

from app.training.adapters.yolo_detection import YoloDetectionAdapter


class YoloSegmentationAdapter(YoloDetectionAdapter):
    task_type = "segmentation"
    supported_metrics = YoloDetectionAdapter.supported_metrics | {
        "mask_loss",
        "miou",
        "mean_dice",
        "per_class_iou",
        "per_class_dice",
    }
