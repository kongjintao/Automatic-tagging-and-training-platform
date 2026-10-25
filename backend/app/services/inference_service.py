from __future__ import annotations

import base64
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from app.db.models import DatasetVersion, ModelVersion, TrainingJob
from app.services.model_artifact_service import resolve_inference_path


SUPPORTED_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
MAX_INFERENCE_IMAGE_BYTES = 50 * 1024 * 1024


class InferenceError(ValueError):
    pass


def is_supported_image_name(filename: str | None) -> bool:
    if not filename:
        return False
    return Path(filename).suffix.lower() in SUPPORTED_IMAGE_SUFFIXES


def verify_image_file(path: Path) -> None:
    try:
        with Image.open(path) as image:
            image.verify()
    except Exception as exc:
        raise InferenceError("Uploaded file is not a readable image") from exc


def run_inference(
    *,
    model_version: ModelVersion,
    training_job: TrainingJob,
    dataset_version: DatasetVersion | None,
    image_path: Path,
    confidence: float,
    image_size: int,
    device: str,
) -> dict:
    model_path = resolve_inference_path(model_version)
    if model_path is None:
        raise InferenceError("Inference checkpoint is missing")
    if training_job.model_name == "unet":
        return _run_unet_inference(
            model_path=model_path,
            model_version=model_version,
            training_job=training_job,
            dataset_version=dataset_version,
            image_path=image_path,
            device=device,
        )
    return _run_yolo_inference(
        model_path=model_path,
        model_version=model_version,
        training_job=training_job,
        dataset_version=dataset_version,
        image_path=image_path,
        confidence=confidence,
        image_size=image_size,
        device=device,
    )


def _pil_to_data_url(image: Image.Image) -> str:
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _ndarray_to_data_url(array: np.ndarray) -> str:
    if array.ndim != 3 or array.shape[2] != 3:
        raise InferenceError("Model output image has invalid shape")
    # Ultralytics plot() returns BGR arrays for OpenCV compatibility.
    rgb = array[:, :, ::-1]
    return _pil_to_data_url(Image.fromarray(rgb.astype(np.uint8), mode="RGB"))


def _tensor_to_list(value) -> list[float]:
    return [float(item) for item in value.detach().cpu().tolist()]


def _run_yolo_inference(
    *,
    model_path: Path,
    model_version: ModelVersion,
    training_job: TrainingJob,
    dataset_version: DatasetVersion | None,
    image_path: Path,
    confidence: float,
    image_size: int,
    device: str,
) -> dict:
    from ultralytics import YOLO

    model = YOLO(str(model_path))
    predict_args = {
        "source": str(image_path),
        "imgsz": image_size,
        "conf": confidence,
        "verbose": False,
    }
    if device != "auto":
        predict_args["device"] = device
    results = model.predict(**predict_args)
    if not results:
        raise InferenceError("Model did not return inference results")

    result = results[0]
    predictions: list[dict] = []
    names = _yolo_display_names(dataset_version, result.names or {})
    probs = getattr(result, "probs", None)
    top_prediction: dict | None = None
    if probs is not None:
        top_indices = list(getattr(probs, "top5", []) or [])
        top_conf = getattr(probs, "top5conf", None)
        confidences = _tensor_to_list(top_conf) if top_conf is not None else []
        for rank, class_id in enumerate(top_indices):
            prediction = {
                "rank": rank + 1,
                "class_id": int(class_id),
                "label": str(names.get(int(class_id), class_id)),
                "confidence": confidences[rank] if rank < len(confidences) else None,
            }
            predictions.append(prediction)
            if rank == 0:
                top_prediction = prediction
    else:
        boxes = getattr(result, "boxes", None)
        mask_polygons = _extract_yolo_mask_polygons(result)
        keypoints = _extract_yolo_keypoints(result)
        if boxes is not None:
            for index, box in enumerate(boxes):
                class_id = int(box.cls[0].item()) if box.cls is not None else -1
                prediction = {
                    "index": index + 1,
                    "class_id": class_id,
                    "label": str(names.get(class_id, class_id)),
                    "confidence": float(box.conf[0].item()) if box.conf is not None else None,
                    "box_xyxy": _tensor_to_list(box.xyxy[0]) if box.xyxy is not None else None,
                }
                if index < len(mask_polygons):
                    prediction["polygon"] = mask_polygons[index]
                if index < len(keypoints):
                    prediction["keypoints"] = keypoints[index]
                predictions.append(prediction)

        obb_predictions = _extract_yolo_obb_predictions(result, names)
        if obb_predictions:
            predictions = obb_predictions

    output_image = _ndarray_to_data_url(result.plot())
    return {
        "model_id": model_version.id,
        "model_name": model_version.model_name,
        "task_type": training_job.task_type,
        "output_type": "classification" if probs is not None else "vision",
        "output_image": output_image,
        "predictions": predictions,
        "summary": {
            "prediction_count": len(predictions),
            "checkpoint": str(model_path),
            "top_prediction": top_prediction,
        },
    }


def _extract_yolo_mask_polygons(result) -> list[list[list[float]]]:
    masks = getattr(result, "masks", None)
    if masks is None or getattr(masks, "xy", None) is None:
        return []
    polygons = []
    for polygon in masks.xy:
        polygons.append([[float(x), float(y)] for x, y in polygon.tolist()])
    return polygons


def _extract_yolo_keypoints(result) -> list[list[list[float]]]:
    keypoints = getattr(result, "keypoints", None)
    if keypoints is None or getattr(keypoints, "xy", None) is None:
        return []
    return [
        [[float(x), float(y)] for x, y in instance]
        for instance in keypoints.xy.detach().cpu().tolist()
    ]


def _extract_yolo_obb_predictions(result, names: dict) -> list[dict]:
    obb = getattr(result, "obb", None)
    if obb is None or getattr(obb, "cls", None) is None:
        return []
    points = getattr(obb, "xyxyxyxy", None)
    predictions = []
    for index, class_tensor in enumerate(obb.cls):
        class_id = int(class_tensor.item())
        prediction = {
            "index": index + 1,
            "class_id": class_id,
            "label": str(names.get(class_id, class_id)),
            "confidence": float(obb.conf[index].item()) if getattr(obb, "conf", None) is not None else None,
        }
        if points is not None:
            prediction["polygon"] = [
                [float(x), float(y)] for x, y in points[index].detach().cpu().tolist()
            ]
        predictions.append(prediction)
    return predictions


def _yolo_display_names(dataset_version: DatasetVersion | None, fallback_names: dict) -> dict[int, str]:
    if dataset_version is None or not dataset_version.class_map_json:
        return {int(key): str(value) for key, value in fallback_names.items()}
    mapped = {
        int(row.get("class_id", 0)): str(row.get("label_name"))
        for row in dataset_version.class_map_json.get("classes", [])
        if row.get("label_name") is not None
    }
    if not mapped:
        return {int(key): str(value) for key, value in fallback_names.items()}
    return mapped


def _run_unet_inference(
    *,
    model_path: Path,
    model_version: ModelVersion,
    training_job: TrainingJob,
    dataset_version: DatasetVersion | None,
    image_path: Path,
    device: str,
) -> dict:
    import torch

    from app.training.control import normalize_torch_device
    from app.training.unet_train import UNet

    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    args = dict(checkpoint.get("args") or training_job.normalized_config_json or training_job.config_json or {})
    image_size = int(args.get("image_size", args.get("imgsz", 640)))
    base_channels = int(args.get("base_channels", 32))
    num_classes = int(checkpoint.get("num_classes") or _num_classes_from_version(dataset_version) or 2)
    torch_device = normalize_torch_device("cpu" if device == "auto" else device)

    model = UNet(in_channels=3, num_classes=num_classes, base_channels=base_channels).to(torch_device)
    state = checkpoint.get("model")
    if state is None:
        raise InferenceError("U-Net checkpoint does not contain model weights")
    model.load_state_dict(state)
    model.eval()

    with Image.open(image_path) as original:
        original_rgb = original.convert("RGB")
    resized = original_rgb.resize((image_size, image_size), Image.Resampling.BILINEAR)
    image_array = np.asarray(resized, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(image_array).permute(2, 0, 1).unsqueeze(0).to(torch_device)

    with torch.no_grad():
        logits = model(tensor)
        probabilities = torch.softmax(logits, dim=1)
        prediction = probabilities.argmax(dim=1).squeeze(0).detach().cpu().numpy().astype(np.uint8)

    mask = Image.fromarray(prediction, mode="L").resize(original_rgb.size, Image.Resampling.NEAREST)
    mask_array = np.asarray(mask, dtype=np.uint8)
    names, colors = _class_names_and_colors(dataset_version, num_classes)
    overlay = _build_segmentation_overlay(original_rgb, mask_array, colors)
    distribution = _mask_distribution(mask_array, names)
    return {
        "model_id": model_version.id,
        "model_name": training_job.model_name,
        "task_type": training_job.task_type,
        "output_type": "semantic_segmentation",
        "output_image": _pil_to_data_url(overlay),
        "predictions": distribution,
        "summary": {
            "num_classes": num_classes,
            "checkpoint": str(model_path),
            "image_size": image_size,
        },
    }


def _num_classes_from_version(dataset_version: DatasetVersion | None) -> int | None:
    if dataset_version is None or not dataset_version.class_map_json:
        return None
    class_ids = [0]
    for row in dataset_version.class_map_json.get("classes", []):
        class_ids.append(int(row.get("class_id", 0)))
    return max(class_ids) + 1 if class_ids else None


def _class_names_and_colors(dataset_version: DatasetVersion | None, num_classes: int) -> tuple[dict[int, str], dict[int, str]]:
    names = {class_id: f"class_{class_id}" for class_id in range(num_classes)}
    colors = {class_id: "#000000" for class_id in range(num_classes)}
    names[0] = "background"
    if dataset_version is None or not dataset_version.class_map_json:
        return names, colors

    for row in dataset_version.class_map_json.get("classes", []):
        class_id = int(row.get("class_id", 0))
        names[class_id] = str(row.get("label_name", names.get(class_id, class_id)))
        colors[class_id] = str(row.get("color") or colors.get(class_id, "#00d9ff"))
    return names, colors


def _hex_to_rgb(color: str) -> tuple[int, int, int]:
    normalized = color.strip().lstrip("#")
    if len(normalized) != 6:
        return 0, 217, 255
    try:
        return int(normalized[0:2], 16), int(normalized[2:4], 16), int(normalized[4:6], 16)
    except ValueError:
        return 0, 217, 255


def _build_segmentation_overlay(original: Image.Image, mask_array: np.ndarray, colors: dict[int, str]) -> Image.Image:
    overlay_array = np.zeros((mask_array.shape[0], mask_array.shape[1], 4), dtype=np.uint8)
    for class_id, color in colors.items():
        if class_id == 0:
            continue
        rgb = _hex_to_rgb(color)
        overlay_array[mask_array == class_id] = [rgb[0], rgb[1], rgb[2], 128]
    overlay = Image.fromarray(overlay_array, mode="RGBA")
    return Image.alpha_composite(original.convert("RGBA"), overlay)


def _mask_distribution(mask_array: np.ndarray, names: dict[int, str]) -> list[dict]:
    total = max(1, int(mask_array.size))
    rows = []
    for class_id in sorted(int(value) for value in np.unique(mask_array)):
        pixels = int((mask_array == class_id).sum())
        rows.append(
            {
                "class_id": class_id,
                "label": names.get(class_id, f"class_{class_id}"),
                "pixels": pixels,
                "ratio": pixels / total,
            }
        )
    return rows
