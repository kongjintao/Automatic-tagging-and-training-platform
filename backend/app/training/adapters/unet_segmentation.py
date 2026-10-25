from __future__ import annotations

from app.training.adapters.base import ModelAdapter, ParamSpec


class UnetSegmentationAdapter(ModelAdapter):
    task_type = "segmentation"
    model_name = "unet"
    task_family = "semantic_segmentation"
    export_formats = {"unet_mask"}
    supported_metrics = {
        "train/loss",
        "val/loss",
        "test/loss",
        "miou",
        "mean_dice",
        "pixel_accuracy",
        "test/miou",
        "test/mean_dice",
        "test/pixel_accuracy",
        "learning_rate",
    }
    default_metrics = ["miou", "mean_dice", "pixel_accuracy", "val/loss"]
    param_specs = {
        "epochs": ParamSpec("epochs", "int", min=1, max=500, default=80),
        "batch_size": ParamSpec("batch_size", "int", choices=[2, 4, 8, 16], default=4),
        "image_size": ParamSpec("image_size", "int", choices=[128, 256, 384, 512, 640], default=512),
        "learning_rate": ParamSpec("learning_rate", "float", min=0.000001, max=1.0, default=0.001),
        "weight_decay": ParamSpec("weight_decay", "float", min=0.0, max=1.0, default=0.0001),
        "optimizer": ParamSpec("optimizer", "string", choices=["Adam", "AdamW", "SGD"], default="AdamW"),
        "base_channels": ParamSpec("base_channels", "int", choices=[16, 32, 64], default=32),
        "num_workers": ParamSpec("num_workers", "int", min=0, max=8, default=0),
        "device": ParamSpec("device", "string", default="cpu"),
    }

    def build_train_args(self, config: dict) -> dict:
        return {
            "epochs": config["epochs"],
            "batch_size": config["batch_size"],
            "image_size": config["image_size"],
            "learning_rate": config["learning_rate"],
            "weight_decay": config["weight_decay"],
            "optimizer": config["optimizer"],
            "base_channels": config["base_channels"],
            "num_workers": config["num_workers"],
            "device": config["device"],
        }
