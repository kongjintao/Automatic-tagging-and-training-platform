from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ParamSpec:
    name: str
    type: str
    min: float | None = None
    max: float | None = None
    choices: list[Any] | None = None
    default: Any | None = None


class ModelAdapter:
    task_type: str
    model_name: str
    supported_metrics: set[str]
    param_specs: dict[str, ParamSpec]
    default_metrics: list[str] = []
    export_formats: set[str] = set()
    weight_name: str | None = None
    task_family: str | None = None

    @property
    def spec(self) -> dict:
        return {
            "task_type": self.task_type,
            "model_name": self.model_name,
            "task_family": self.task_family or self.task_type,
            "weight_name": self.weight_name,
            "export_formats": sorted(self.export_formats),
            "default_metrics": self.default_metrics,
            "supported_metrics": sorted(self.supported_metrics),
            "supported_params": {
                name: {
                    "type": spec.type,
                    "min": spec.min,
                    "max": spec.max,
                    "choices": spec.choices,
                    "default": spec.default,
                }
                for name, spec in self.param_specs.items()
            },
        }

    def validate(self, config: dict, selected_metrics: list[str]) -> dict:
        normalized: dict[str, Any] = {}
        unknown = set(config) - set(self.param_specs)
        if unknown:
            raise ValueError(f"Unsupported parameters for {self.model_name}: {sorted(unknown)}")

        for name, spec in self.param_specs.items():
            value = config.get(name, spec.default)
            if value is None:
                continue
            if spec.choices and value not in spec.choices:
                raise ValueError(f"{name} must be one of {spec.choices}")
            if spec.type == "int":
                value = int(value)
            elif spec.type == "float":
                value = float(value)
            elif spec.type == "string":
                value = str(value)
            elif spec.type == "array":
                if not isinstance(value, list):
                    raise ValueError(f"{name} must be a list")
            elif spec.type == "boolean":
                if isinstance(value, str):
                    value = value.lower() in {"1", "true", "yes", "on"}
                else:
                    value = bool(value)
            if spec.min is not None and isinstance(value, int | float) and value < spec.min:
                raise ValueError(f"{name} must be >= {spec.min}")
            if spec.max is not None and isinstance(value, int | float) and value > spec.max:
                raise ValueError(f"{name} must be <= {spec.max}")
            normalized[name] = value

        unsupported_metrics = set(selected_metrics) - self.supported_metrics
        if unsupported_metrics:
            raise ValueError(f"Unsupported metrics for {self.model_name}: {sorted(unsupported_metrics)}")
        normalized["selected_metrics"] = selected_metrics
        return normalized

    def build_train_args(self, config: dict) -> dict:
        raise NotImplementedError
