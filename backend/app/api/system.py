from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

import torch
from fastapi import APIRouter, Depends

from app.api.deps import get_current_user
from app.db.models import User


router = APIRouter(prefix="/system", tags=["system"])


def _package_version(package: str) -> str | None:
    try:
        return version(package)
    except PackageNotFoundError:
        return None


@router.get("/runtime")
def runtime(_: User = Depends(get_current_user)) -> dict:
    cuda_available = torch.cuda.is_available()
    devices = ["cpu"]
    if cuda_available:
        devices.extend([str(index) for index in range(torch.cuda.device_count())])
    return {
        "ultralytics_version": _package_version("ultralytics"),
        "torch_version": torch.__version__,
        "cuda_available": cuda_available,
        "cuda_device_count": torch.cuda.device_count() if cuda_available else 0,
        "devices": devices,
    }
