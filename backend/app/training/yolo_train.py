from __future__ import annotations

from pathlib import Path

import yaml

from app.training.control import StopCallback, raise_if_stopped


def train_yolo(
    data_yaml: Path,
    project_dir: Path,
    run_name: str,
    args: dict,
    stop_requested: StopCallback | None = None,
) -> None:
    from ultralytics import YOLO

    resume_checkpoint = args.get("resume_checkpoint")
    model = YOLO(resume_checkpoint or args["model"])
    if stop_requested is not None:
        for event_name in ("on_train_start", "on_train_epoch_start", "on_train_batch_start", "on_val_start"):
            model.add_callback(event_name, lambda *_args, **_kwargs: raise_if_stopped(stop_requested))

    data_path = str(data_yaml)
    if args.get("data_mode") == "directory":
        with data_yaml.open("r", encoding="utf-8") as handle:
            config = yaml.safe_load(handle) or {}
        data_path = str(Path(config.get("path", data_yaml.parent)).resolve())

    ignored_keys = {"model", "data_mode", "yolo_task", "resume_checkpoint"}
    train_args = {key: value for key, value in args.items() if key not in ignored_keys and value is not None}
    if resume_checkpoint:
        model.train(resume=True, **train_args)
        return
    model.train(data=data_path, project=str(project_dir), name=run_name, exist_ok=True, **train_args)
