from __future__ import annotations

from app.training.adapters.base import ModelAdapter, ParamSpec


class YoloDetectionAdapter(ModelAdapter):
    task_type = "detection"
    supported_metrics = {
        "train/box_loss",
        "train/cls_loss",
        "train/dfl_loss",
        "val/box_loss",
        "val/cls_loss",
        "val/dfl_loss",
        "precision",
        "recall",
        "f1_score",
        "map50",
        "map5095",
        "per_class_precision",
        "per_class_recall",
        "epoch_time",
        "gpu_memory",
    }
    param_specs = {
        "epochs": ParamSpec("epochs", "int", min=1, max=500, default=50),
        "batch_size": ParamSpec("batch_size", "int", choices=[4, 8, 16, 32, 64], default=16),
        "image_size": ParamSpec("image_size", "int", choices=[320, 416, 512, 640, 1024], default=640),
        "learning_rate": ParamSpec("learning_rate", "float", min=0.000001, max=1.0, default=0.001),
        "optimizer": ParamSpec("optimizer", "string", choices=["auto", "SGD", "Adam", "AdamW"], default="auto"),
        "device": ParamSpec("device", "string", default="cpu"),
        "augmentations": ParamSpec("augmentations", "array", default=[]),
    }

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name

    def build_train_args(self, config: dict) -> dict:
        return {
            "model": f"{self.model_name}.pt",
            "epochs": config["epochs"],
            "batch": config["batch_size"],
            "imgsz": config["image_size"],
            "lr0": config["learning_rate"],
            "optimizer": config["optimizer"],
            "device": config["device"],
        }
