from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"


class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=128)


class ProjectCreate(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    description: str | None = None


class DatasetCreate(BaseModel):
    project_id: int
    name: str = Field(min_length=1, max_length=120)
    task_type: str = "detection"


class LabelCreate(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    color: str = "#00d9ff"
    sort_order: int = 0


class LabelUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=120)
    color: str | None = None
    sort_order: int | None = None


class AnnotationUpsert(BaseModel):
    label_id: int
    type: str
    geometry_json: dict


class DatasetVersionCreate(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    export_format: str = "yolo"
    train_ratio: float = Field(default=0.8, ge=0.0, le=1.0)
    val_ratio: float = Field(default=0.2, ge=0.0, le=1.0)
    test_ratio: float = Field(default=0.0, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_ratios(self) -> "DatasetVersionCreate":
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if total <= 0:
            raise ValueError("At least one split ratio must be greater than 0")
        return self


class TrainingJobCreate(BaseModel):
    dataset_version_id: int
    task_type: str = "detection"
    model_name: str = "yolo26n"
    config: dict
    selected_metrics: list[str] = Field(default_factory=list)


class ImageClassificationLabelUpdate(BaseModel):
    label_id: int | None = None


class AgentHistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=2000)


class AgentChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    history: list[AgentHistoryMessage] = Field(default_factory=list, max_length=16)
    dataset_id: int | None = None
    training_job_id: int | None = None
    model_id: int | None = None
    context: dict = Field(default_factory=dict)
