from __future__ import annotations

from app.training.adapters.base import ModelAdapter, ParamSpec


YOLO_COMMON_PARAMS = {
    "epochs": ParamSpec("epochs", "int", min=1, max=500, default=50),
    "batch_size": ParamSpec("batch_size", "int", choices=[1, 2, 4, 8, 16, 32, 64], default=16),
    "image_size": ParamSpec("image_size", "int", choices=[320, 416, 512, 640, 768, 1024, 1280], default=640),
    "device": ParamSpec("device", "string", default="cpu"),
    "optimizer": ParamSpec("optimizer", "string", choices=["auto", "SGD", "Adam", "AdamW"], default="auto"),
    "learning_rate": ParamSpec("learning_rate", "float", min=0.000001, max=1.0, default=0.001),
    "lrf": ParamSpec("lrf", "float", min=0.000001, max=1.0, default=0.01),
    "weight_decay": ParamSpec("weight_decay", "float", min=0.0, max=1.0, default=0.0005),
    "patience": ParamSpec("patience", "int", min=0, max=300, default=50),
    "workers": ParamSpec("workers", "int", min=0, max=16, default=0),
    "cache": ParamSpec("cache", "boolean", default=False),
    "amp": ParamSpec("amp", "boolean", default=True),
    "pretrained": ParamSpec("pretrained", "boolean", default=True),
    "seed": ParamSpec("seed", "int", min=0, max=999999, default=0),
}


YOLO_METRICS = {
    "detection": {
        "train/box_loss",
        "train/cls_loss",
        "train/dfl_loss",
        "val/box_loss",
        "val/cls_loss",
        "val/dfl_loss",
        "metrics/precision(B)",
        "metrics/recall(B)",
        "metrics/mAP50(B)",
        "metrics/mAP50-95(B)",
        "fitness",
        "epoch_time",
        "gpu_memory",
    },
    "instance_segmentation": {
        "train/box_loss",
        "train/seg_loss",
        "train/cls_loss",
        "train/dfl_loss",
        "val/box_loss",
        "val/seg_loss",
        "val/cls_loss",
        "val/dfl_loss",
        "metrics/precision(B)",
        "metrics/recall(B)",
        "metrics/mAP50(B)",
        "metrics/mAP50-95(B)",
        "metrics/precision(M)",
        "metrics/recall(M)",
        "metrics/mAP50(M)",
        "metrics/mAP50-95(M)",
        "fitness",
        "epoch_time",
        "gpu_memory",
    },
    "classification": {
        "train/loss",
        "val/loss",
        "metrics/accuracy_top1",
        "metrics/accuracy_top5",
        "fitness",
        "epoch_time",
        "gpu_memory",
    },
    "pose": {
        "train/box_loss",
        "train/pose_loss",
        "train/kobj_loss",
        "train/cls_loss",
        "train/dfl_loss",
        "val/box_loss",
        "val/pose_loss",
        "val/kobj_loss",
        "val/cls_loss",
        "val/dfl_loss",
        "metrics/precision(B)",
        "metrics/recall(B)",
        "metrics/mAP50(B)",
        "metrics/mAP50-95(B)",
        "metrics/precision(P)",
        "metrics/recall(P)",
        "metrics/mAP50(P)",
        "metrics/mAP50-95(P)",
        "fitness",
        "epoch_time",
        "gpu_memory",
    },
    "obb": {
        "train/box_loss",
        "train/cls_loss",
        "train/dfl_loss",
        "val/box_loss",
        "val/cls_loss",
        "val/dfl_loss",
        "metrics/precision(B)",
        "metrics/recall(B)",
        "metrics/mAP50(B)",
        "metrics/mAP50-95(B)",
        "fitness",
        "epoch_time",
        "gpu_memory",
    },
}


YOLO_DEFAULT_METRICS = {
    "detection": ["metrics/mAP50(B)", "metrics/mAP50-95(B)", "metrics/precision(B)", "metrics/recall(B)"],
    "instance_segmentation": [
        "metrics/mAP50(M)",
        "metrics/mAP50-95(M)",
        "metrics/precision(M)",
        "metrics/recall(M)",
    ],
    "classification": ["metrics/accuracy_top1", "metrics/accuracy_top5", "val/loss"],
    "pose": ["metrics/mAP50(P)", "metrics/mAP50-95(P)", "metrics/precision(P)", "metrics/recall(P)"],
    "obb": ["metrics/mAP50(B)", "metrics/mAP50-95(B)", "metrics/precision(B)", "metrics/recall(B)"],
}


class YoloAdapter(ModelAdapter):
    param_specs = YOLO_COMMON_PARAMS

    def __init__(
        self,
        *,
        task_type: str,
        model_name: str,
        weight_name: str,
        yolo_task: str,
        export_format: str,
    ) -> None:
        self.task_type = task_type
        self.model_name = model_name
        self.weight_name = weight_name
        self.yolo_task = yolo_task
        self.export_formats = {export_format}
        self.supported_metrics = YOLO_METRICS[task_type]
        self.default_metrics = YOLO_DEFAULT_METRICS[task_type]

    def build_train_args(self, config: dict) -> dict:
        return {
            "model": self.weight_name,
            "yolo_task": self.yolo_task,
            "data_mode": "directory" if self.yolo_task == "classify" else "yaml",
            "epochs": config["epochs"],
            "batch": config["batch_size"],
            "imgsz": config["image_size"],
            "device": config["device"],
            "optimizer": config["optimizer"],
            "lr0": config["learning_rate"],
            "lrf": config["lrf"],
            "weight_decay": config["weight_decay"],
            "patience": config["patience"],
            "workers": config["workers"],
            "cache": config["cache"],
            "amp": config["amp"],
            "pretrained": config["pretrained"],
            "seed": config["seed"],
        }
