from __future__ import annotations

from app.training.adapters.base import ModelAdapter
from app.training.adapters.unet_segmentation import UnetSegmentationAdapter
from app.training.adapters.yolo import YoloAdapter


YOLO26_SIZES = ("n", "s", "m")


def _build_yolo26_adapters() -> list[ModelAdapter]:
    groups = [
        ("detection", "detect", "", "yolo"),
        ("instance_segmentation", "segment", "-seg", "yolo_seg"),
        ("classification", "classify", "-cls", "yolo_classify"),
        ("pose", "pose", "-pose", "yolo_pose"),
        ("obb", "obb", "-obb", "yolo_obb"),
    ]
    adapters: list[ModelAdapter] = []
    for task_type, yolo_task, suffix, export_format in groups:
        for size in YOLO26_SIZES:
            model_name = f"yolo26{size}{suffix}"
            adapters.append(
                YoloAdapter(
                    task_type=task_type,
                    model_name=model_name,
                    weight_name=f"{model_name}.pt",
                    yolo_task=yolo_task,
                    export_format=export_format,
                )
            )
    return adapters


def build_model_catalog() -> dict[tuple[str, str], ModelAdapter]:
    adapters = [*_build_yolo26_adapters(), UnetSegmentationAdapter()]
    return {(adapter.task_type, adapter.model_name): adapter for adapter in adapters}
