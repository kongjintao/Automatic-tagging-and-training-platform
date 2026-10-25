from __future__ import annotations

import csv
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from app.training.control import StopCallback, normalize_torch_device, raise_if_stopped


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


class SegmentationDataset(Dataset):
    def __init__(self, images_dir: Path, masks_dir: Path, image_size: int) -> None:
        self.images_dir = images_dir
        self.masks_dir = masks_dir
        self.image_size = image_size
        self.image_paths = sorted(path for path in images_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES)
        if not self.image_paths:
            raise ValueError(f"No images found in {images_dir}")

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image_path = self.image_paths[index]
        mask_path = self.masks_dir / f"{image_path.stem}.png"
        if not mask_path.exists():
            raise FileNotFoundError(f"Mask not found for {image_path.name}: {mask_path}")

        with Image.open(image_path) as image:
            image = image.convert("RGB").resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
            image_array = np.asarray(image, dtype=np.float32) / 255.0

        with Image.open(mask_path) as mask:
            mask = mask.convert("L").resize((self.image_size, self.image_size), Image.Resampling.NEAREST)
            mask_array = np.asarray(mask, dtype=np.int64)

        image_tensor = torch.from_numpy(image_array).permute(2, 0, 1)
        mask_tensor = torch.from_numpy(mask_array)
        return image_tensor, mask_tensor


class DoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNet(nn.Module):
    def __init__(self, in_channels: int, num_classes: int, base_channels: int) -> None:
        super().__init__()
        self.down1 = DoubleConv(in_channels, base_channels)
        self.pool1 = nn.MaxPool2d(2)
        self.down2 = DoubleConv(base_channels, base_channels * 2)
        self.pool2 = nn.MaxPool2d(2)
        self.down3 = DoubleConv(base_channels * 2, base_channels * 4)
        self.pool3 = nn.MaxPool2d(2)
        self.bridge = DoubleConv(base_channels * 4, base_channels * 8)
        self.up3 = nn.ConvTranspose2d(base_channels * 8, base_channels * 4, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(base_channels * 8, base_channels * 4)
        self.up2 = nn.ConvTranspose2d(base_channels * 4, base_channels * 2, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(base_channels * 4, base_channels * 2)
        self.up1 = nn.ConvTranspose2d(base_channels * 2, base_channels, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(base_channels * 2, base_channels)
        self.out = nn.Conv2d(base_channels, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        d1 = self.down1(x)
        d2 = self.down2(self.pool1(d1))
        d3 = self.down3(self.pool2(d2))
        bridge = self.bridge(self.pool3(d3))
        x = self.up3(bridge)
        x = self.dec3(torch.cat([x, d3], dim=1))
        x = self.up2(x)
        x = self.dec2(torch.cat([x, d2], dim=1))
        x = self.up1(x)
        x = self.dec1(torch.cat([x, d1], dim=1))
        return self.out(x)


def _resolve_device(device_name: str) -> torch.device:
    return normalize_torch_device(device_name)


def _build_optimizer(name: str, model: nn.Module, learning_rate: float, weight_decay: float) -> torch.optim.Optimizer:
    if name == "SGD":
        return torch.optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9, weight_decay=weight_decay)
    if name == "Adam":
        return torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    return torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)


def _load_dataset_config(data_yaml: Path) -> dict:
    with data_yaml.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    root = Path(config.get("path", data_yaml.parent)).resolve()
    config["root"] = root
    return config


def _resolve_data_dir(root: Path, value: str | None, default: str) -> Path:
    path = Path(value or default)
    if path.is_absolute():
        return path
    return root / path


def _contains_images(images_dir: Path) -> bool:
    return images_dir.exists() and any(path.suffix.lower() in IMAGE_SUFFIXES for path in images_dir.iterdir())


def _build_required_split_dataset(config: dict, root: Path, split: str, image_size: int) -> SegmentationDataset:
    images_dir = _resolve_data_dir(root, config.get(f"{split}_images"), f"images/{split}")
    masks_dir = _resolve_data_dir(root, config.get(f"{split}_masks"), f"masks/{split}")
    return SegmentationDataset(images_dir, masks_dir, image_size)


def _build_optional_split_dataset(config: dict, root: Path, split: str, image_size: int) -> SegmentationDataset | None:
    images_key = f"{split}_images"
    masks_key = f"{split}_masks"
    if not config.get(images_key) or not config.get(masks_key):
        return None
    images_dir = _resolve_data_dir(root, config.get(images_key), f"images/{split}")
    masks_dir = _resolve_data_dir(root, config.get(masks_key), f"masks/{split}")
    if not _contains_images(images_dir) or not masks_dir.exists():
        return None
    return SegmentationDataset(images_dir, masks_dir, image_size)


def _infer_num_classes(train_dataset: SegmentationDataset, configured_num_classes: int | None) -> int:
    if configured_num_classes and configured_num_classes > 1:
        return configured_num_classes
    max_class_id = 0
    for _, mask in train_dataset:
        max_class_id = max(max_class_id, int(mask.max().item()))
    return max(2, max_class_id + 1)


def _configured_num_classes(config: dict, args: dict) -> int | None:
    if args.get("num_classes"):
        return int(args["num_classes"])
    if config.get("num_classes"):
        return int(config["num_classes"])
    names = config.get("names")
    if isinstance(names, dict) and names:
        return len(names)
    if isinstance(names, list) and names:
        return len(names)
    return None


def _evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    num_classes: int,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_pixels = 0
    correct_pixels = 0
    intersections = torch.zeros(num_classes, dtype=torch.float64, device=device)
    unions = torch.zeros(num_classes, dtype=torch.float64, device=device)
    dice_denominators = torch.zeros(num_classes, dtype=torch.float64, device=device)

    with torch.no_grad():
        for images, masks in loader:
            images = images.to(device)
            masks = masks.to(device)
            logits = model(images)
            loss = criterion(logits, masks)
            total_loss += float(loss.item()) * images.size(0)
            predictions = logits.argmax(dim=1)
            total_pixels += masks.numel()
            correct_pixels += int((predictions == masks).sum().item())

            for class_id in range(num_classes):
                pred_mask = predictions == class_id
                true_mask = masks == class_id
                intersections[class_id] += (pred_mask & true_mask).sum()
                unions[class_id] += (pred_mask | true_mask).sum()
                dice_denominators[class_id] += pred_mask.sum() + true_mask.sum()

    valid_iou = unions > 0
    valid_dice = dice_denominators > 0
    iou = torch.where(valid_iou, intersections / unions.clamp_min(1), torch.zeros_like(unions))
    dice = torch.where(
        valid_dice,
        (2 * intersections) / dice_denominators.clamp_min(1),
        torch.zeros_like(dice_denominators),
    )
    return {
        "loss": total_loss / max(1, len(loader.dataset)),
        "pixel_accuracy": correct_pixels / max(1, total_pixels),
        "miou": float(iou[valid_iou].mean().item()) if valid_iou.any() else 0.0,
        "mean_dice": float(dice[valid_dice].mean().item()) if valid_dice.any() else 0.0,
    }


def train_unet(
    data_yaml: Path,
    project_dir: Path,
    run_name: str,
    args: dict,
    stop_requested: StopCallback | None = None,
    log_callback: Callable[[str], None] | None = None,
) -> None:
    config = _load_dataset_config(data_yaml)
    root = config["root"]
    image_size = int(args["image_size"])
    batch_size = int(args["batch_size"])
    num_workers = int(args.get("num_workers", 0))
    device = _resolve_device(str(args.get("device", "cpu")))
    run_dir = project_dir / run_name
    weights_dir = run_dir / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)

    train_dataset = _build_required_split_dataset(config, root, "train", image_size)
    val_dataset = _build_required_split_dataset(config, root, "val", image_size)
    test_dataset = _build_optional_split_dataset(config, root, "test", image_size)
    num_classes = _infer_num_classes(train_dataset, _configured_num_classes(config, args))
    if log_callback:
        log_callback(
            "U-Net data loaded: "
            f"train={len(train_dataset)}, val={len(val_dataset)}, "
            f"test={len(test_dataset) if test_dataset is not None else 0}, num_classes={num_classes}"
        )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = (
        DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
        if test_dataset is not None
        else None
    )

    model = UNet(in_channels=3, num_classes=num_classes, base_channels=int(args["base_channels"])).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = _build_optimizer(
        str(args.get("optimizer", "AdamW")),
        model,
        float(args["learning_rate"]),
        float(args.get("weight_decay", 0.0)),
    )

    resume_checkpoint = args.get("resume_checkpoint")
    start_epoch = 1
    best_miou = -1.0
    if resume_checkpoint:
        checkpoint_path = Path(str(resume_checkpoint))
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        if checkpoint.get("optimizer"):
            optimizer.load_state_dict(checkpoint["optimizer"])
        start_epoch = int(checkpoint.get("epoch", 0)) + 1
        best_miou = float(checkpoint.get("best_miou", -1.0))
        if log_callback:
            log_callback(f"Resuming U-Net from {checkpoint_path} at epoch {start_epoch}")

    results_path = run_dir / "results.csv"
    append_results = bool(resume_checkpoint and results_path.exists())
    with results_path.open("a" if append_results else "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["epoch", "train/loss", "val/loss", "pixel_accuracy", "miou", "mean_dice", "learning_rate"],
        )
        if not append_results:
            writer.writeheader()

        for epoch in range(start_epoch, int(args["epochs"]) + 1):
            raise_if_stopped(stop_requested)
            model.train()
            train_loss = 0.0
            for images, masks in train_loader:
                raise_if_stopped(stop_requested)
                images = images.to(device)
                masks = masks.to(device)
                optimizer.zero_grad(set_to_none=True)
                logits = model(images)
                loss = criterion(logits, masks)
                loss.backward()
                optimizer.step()
                train_loss += float(loss.item()) * images.size(0)

            raise_if_stopped(stop_requested)
            val_metrics = _evaluate(model, val_loader, criterion, device, num_classes)
            row = {
                "epoch": epoch,
                "train/loss": train_loss / max(1, len(train_loader.dataset)),
                "val/loss": val_metrics["loss"],
                "pixel_accuracy": val_metrics["pixel_accuracy"],
                "miou": val_metrics["miou"],
                "mean_dice": val_metrics["mean_dice"],
                "learning_rate": optimizer.param_groups[0]["lr"],
            }
            writer.writerow(row)
            handle.flush()
            if log_callback:
                log_callback(
                    f"Epoch {epoch}/{int(args['epochs'])}: "
                    f"train/loss={row['train/loss']:.6f}, "
                    f"val/loss={row['val/loss']:.6f}, "
                    f"pixel_accuracy={row['pixel_accuracy']:.6f}, "
                    f"miou={row['miou']:.6f}, "
                    f"mean_dice={row['mean_dice']:.6f}"
                )

            checkpoint = {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch,
                "args": args,
                "num_classes": num_classes,
                "best_miou": max(best_miou, val_metrics["miou"]),
            }
            torch.save(checkpoint, weights_dir / "last.pt")
            if val_metrics["miou"] >= best_miou:
                best_miou = val_metrics["miou"]
                checkpoint["best_miou"] = best_miou
                torch.save(checkpoint, weights_dir / "best.pt")
                if log_callback:
                    log_callback(f"Saved new best.pt at epoch {epoch} with miou={best_miou:.6f}")

    if test_loader is not None:
        raise_if_stopped(stop_requested)
        best_path = weights_dir / "best.pt"
        if best_path.exists():
            checkpoint = torch.load(best_path, map_location=device)
            model.load_state_dict(checkpoint["model"])
        test_metrics = _evaluate(model, test_loader, criterion, device, num_classes)
        if log_callback:
            log_callback(
                "Test metrics: "
                f"test/loss={test_metrics['loss']:.6f}, "
                f"test/pixel_accuracy={test_metrics['pixel_accuracy']:.6f}, "
                f"test/miou={test_metrics['miou']:.6f}, "
                f"test/mean_dice={test_metrics['mean_dice']:.6f}"
            )
        test_results_path = run_dir / "test_results.csv"
        with test_results_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["epoch", "test/loss", "test/pixel_accuracy", "test/miou", "test/mean_dice"],
            )
            writer.writeheader()
            writer.writerow(
                {
                    "epoch": int(args["epochs"]),
                    "test/loss": test_metrics["loss"],
                    "test/pixel_accuracy": test_metrics["pixel_accuracy"],
                    "test/miou": test_metrics["miou"],
                    "test/mean_dice": test_metrics["mean_dice"],
                }
            )
