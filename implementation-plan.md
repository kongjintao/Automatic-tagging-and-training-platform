# 视觉任务自动化训练与标注平台实现方案

## 1. 项目定位

本平台定位为面向计算机视觉任务的自动化标注与真实模型训练系统，核心目标是打通完整闭环：

```text
项目创建 -> 数据集上传 -> 人工标注 -> 数据集版本构建 -> 真实模型训练
-> 训练监控 -> 模型评估 -> 模型仓库 -> Agent 只读分析建议
```

当前优先级：

1. 目标检测优先，先打通 YOLO 检测训练闭环。
2. 图像分割第二阶段实现，优先复用检测训练框架。
3. 模型必须真实训练，不做纯模拟进度。
4. 数据库使用 MySQL。
5. 用户权限分为管理员和普通用户；取消标注员与算法工程师的业务权限差异。
6. Agent 使用 DeepSeek API，但只能做只读分析和建议，不能执行平台操作。

## 2. 总体技术架构

```text
Vue3 前端
  -> FastAPI 后端
    -> MySQL 元数据
    -> 本地 storage/ 文件存储
    -> Redis + Celery 训练任务队列
      -> 部署服务器 / GPU 训练节点
      -> YOLO / 分割模型训练进程
      -> metrics.csv / results.json / log.txt / best.pt
    -> DeepSeek Agent 只读分析服务
```

推荐技术栈：

| 层级 | 技术选型 |
|---|---|
| 前端 | Vue3 + Vite + TypeScript + Element Plus |
| 标注画布 | Fabric.js |
| 图表 | ECharts |
| 状态管理 | Pinia |
| 后端 | Python + FastAPI |
| 数据库 | MySQL |
| ORM | SQLAlchemy / SQLModel |
| 任务队列 | Redis + Celery |
| 文件存储 | MVP 使用本地 storage/，后续可换 MinIO |
| 目标检测 | Ultralytics YOLOv8 |
| 图像分割 | 第二阶段优先 YOLOv8-seg，后续可扩展 U-Net / SegFormer |
| Agent | DeepSeek API，后端代理调用 |

## 3. 系统架构图

```mermaid
flowchart TD
  A["Vue3 前端"] --> B["FastAPI 后端 API"]
  B --> C["MySQL 元数据"]
  B --> D["storage/ 文件存储"]
  B --> E["Redis + Celery"]
  E --> M["部署服务器 / GPU 训练节点"]
  M --> F["真实训练进程"]
  F --> G["训练日志 log.txt"]
  F --> H["训练指标 results.csv / metrics.json"]
  F --> I["模型权重 best.pt / last.pt"]
  B --> J["DeepSeek Agent 代理服务"]
  J --> K["DeepSeek API"]
  B --> L["SSE / WebSocket 训练监控"]
  L --> A
```

## 4. 登录账号与权限模型

平台使用同一个登录界面。管理员是具有系统管理权限的特殊账号，普通用户不再区分标注员和算法工程师。

### 4.1 管理员账号

权限范围：

- 用户管理。
- 用户权限设置。
- 项目管理。
- 数据集管理。
- 标签管理。
- 标注管理。
- 构建数据集版本。
- 创建、启动、停止训练任务。
- 查看和下载模型版本。
- 查看所有训练任务。
- 查看系统资源状态。

### 4.2 普通用户账号

权限范围：

- 创建项目和数据集。
- 上传和查看图片。
- 创建、修改、删除标注。
- 添加、编辑、删除自定义标签名。
- 提交图片标注完成状态。
- 查看标注统计与质量检查结果。
- 构建数据集版本。
- 导出 YOLO / COCO 数据集。
- 创建训练任务。
- 启动、停止训练任务。
- 查看训练日志、指标、模型版本。
- 下载模型文件。
- 使用 Agent 获取只读建议。

限制：

- 不能管理用户。
- 不能修改系统级配置。
- 不能查看不属于自己的私有项目，除非管理员授权。

## 5. 核心业务模块

## 5.1 项目管理模块

功能：

- 创建项目。
- 编辑项目名称和描述。
- 项目成员管理。
- 项目数据集统计。
- 项目训练任务统计。

核心字段：

```text
projects
  id
  name
  description
  owner_id
  created_at
  updated_at
```

## 5.2 数据集模块

功能：

- 创建数据集。
- 上传图片。
- 上传数据集压缩包，压缩包内文件必须符合平台数据集格式规范。
- 自动读取图片宽高、文件大小、格式。
- 图片状态追踪。
- 数据集标注进度统计。
- 标签类别管理。
- 支持用户添加自定义标签名、标签颜色和排序。

图片状态：

```text
unannotated   未标注
in_progress   标注中
completed     已完成
reviewed      已审核
```

核心字段：

```text
datasets
  id
  project_id
  name
  task_type              -- detection / segmentation
  image_count
  status
  created_by
  created_at
  updated_at

images
  id
  dataset_id
  filename
  original_filename
  file_path
  width
  height
  file_size
  status
  uploaded_by
  created_at
  updated_at

labels
  id
  dataset_id
  name
  color
  sort_order
  created_by
  created_at
```

标签设计规则：

- `name` 使用用户输入的自定义标签名，例如 `person`、`car`、`病灶区域`。
- 同一数据集内标签名必须唯一，避免 YOLO / COCO 导出时类别冲突。
- 标签可配置颜色，前端标注框和多边形使用对应颜色展示。
- 删除标签前必须检查是否已有标注引用；已有引用时应禁止删除或要求先迁移标注。
- 导出时按 `sort_order` 生成稳定的类别 id，保证训练可复现。

### 5.2.1 数据集压缩包上传规范

平台支持两种导入方式：

1. 页面批量上传图片，再在平台内标注。
2. 直接上传数据集压缩包，导入已有图片、标签和标注。

压缩包要求：

- 支持 `.zip`，后续可扩展 `.tar.gz`。
- 压缩包根目录必须包含 `dataset.yaml` 或 `manifest.json`。
- 图片文件必须放在规范目录内，不能散落在任意层级。
- 标注文件必须与声明的格式一致。
- 文件路径必须使用相对路径，禁止 `../`、绝对路径和隐藏系统目录。
- 单个压缩包大小、文件数量、单图大小需要做后端限制。

推荐平台原生格式：

```text
dataset.zip
  manifest.json
  images/
    train/
      image_001.jpg
      image_002.jpg
    val/
      image_101.jpg
  annotations/
    train.json
    val.json
  labels.json
```

`manifest.json` 示例：

```json
{
  "name": "demo-detection-dataset",
  "task_type": "detection",
  "format": "platform-json",
  "splits": ["train", "val"],
  "labels_file": "labels.json",
  "annotations": {
    "train": "annotations/train.json",
    "val": "annotations/val.json"
  }
}
```

`labels.json` 示例：

```json
[
  { "name": "person", "color": "#00d9ff", "sort_order": 0 },
  { "name": "car", "color": "#ff6b35", "sort_order": 1 }
]
```

同时兼容 YOLO 检测格式：

```text
dataset.zip
  dataset.yaml
  images/
    train/
    val/
  labels/
    train/
    val/
```

导入校验流程：

```text
1. 上传压缩包到临时目录
2. 校验压缩包大小和文件数量
3. 安全解压，拒绝路径穿越文件
4. 识别格式：platform-json / yolo / coco
5. 校验目录结构、图片格式、标签文件和标注文件
6. 校验 bbox / polygon 坐标合法性
7. 写入 images、labels、annotations
8. 生成导入报告
9. 导入成功后清理临时目录
```

导入失败处理：

- 任意关键文件缺失时拒绝导入。
- 标签名重复时拒绝导入，并提示重复项。
- 图片文件缺失或标注引用不存在图片时拒绝导入。
- 少量非关键图片读取失败时可选择“跳过错误文件继续导入”，但必须在导入报告中列出。
- 导入报告需要保存，便于用户定位格式问题。

## 5.3 标注模块

目标检测优先实现矩形框标注，分割阶段实现多边形标注。

检测标注能力：

- 矩形框绘制。
- 选择、移动、缩放标注框。
- 标签切换。
- 自定义标签名选择与新增。
- 标注列表。
- 快捷键：选择、矩形框、删除、撤销、保存。
- 自动保存和手动保存。
- 重新打开图片时加载历史标注。

分割标注能力：

- 多边形绘制。
- 多边形顶点编辑。
- COCO segmentation 导出。

标注数据结构：

```text
annotations
  id
  image_id
  label_id
  type                  -- bbox / polygon
  geometry_json
  version
  created_by
  created_at
  updated_at
```

矩形框 geometry_json：

```json
{
  "type": "bbox",
  "x": 120,
  "y": 80,
  "width": 240,
  "height": 160
}
```

多边形 geometry_json：

```json
{
  "type": "polygon",
  "points": [
    { "x": 10, "y": 20 },
    { "x": 120, "y": 24 },
    { "x": 98, "y": 160 }
  ]
}
```

## 5.4 数据集版本与导出模块

训练不能直接依赖实时编辑中的标注数据，必须先构建数据集版本。

数据集版本用于保证训练可复现：

```text
dataset_versions
  id
  dataset_id
  name
  task_type
  export_format          -- yolo / coco
  export_path
  image_count
  annotation_count
  train_ratio
  val_ratio
  test_ratio
  created_by
  created_at
```

YOLO 检测导出目录：

```text
storage/exports/version_001/
  images/
    train/
    val/
  labels/
    train/
    val/
  dataset.yaml
```

YOLO label 格式：

```text
class_id x_center y_center width height
```

注意：

- YOLO 坐标必须归一化到 0 到 1。
- 必须校验 bbox 不越界。
- 空标注图片是否参与训练需要配置。
- 类别 id 必须与 dataset.yaml 中 names 顺序一致。

## 5.5 标注质量检查模块

后端先用规则生成质量报告，Agent 只负责解释报告和给建议。

检查项：

- 空标注图片数量。
- bbox 越界。
- bbox 面积过小。
- bbox 宽高异常。
- 重复框。
- 类别分布不均衡。
- 每类样本数量不足。
- 图片尺寸异常。
- 标注完成率不足。

质量报告结构示例：

```json
{
  "image_count": 1248,
  "annotated_images": 473,
  "annotation_instances": 3562,
  "empty_annotation_images": 21,
  "tiny_boxes": 48,
  "out_of_bounds_boxes": 0,
  "duplicate_boxes": 13,
  "class_distribution": {
    "目标A": 1560,
    "目标B": 980,
    "目标C": 710,
    "背景": 180,
    "其他": 132
  }
}
```

## 5.6 真实训练模块

训练任务必须异步执行，不能阻塞 HTTP 请求。

训练流程：

```text
1. 普通用户选择数据集版本
2. 选择任务类型：detection / segmentation
3. 选择模型：yolov8n / yolov8s / yolov8m
4. 设置超参数和需要输出的训练指标
5. 后端创建 training_job，状态 pending
6. 普通用户点击开始训练
7. 后端投递 Celery 任务
8. Celery worker 启动真实训练进程
9. 训练进程写入日志和指标
10. 后端解析训练结果并更新 MySQL
11. 训练完成后生成 model_version
```

训练任务表：

```text
training_jobs
  id
  dataset_version_id
  created_by
  task_type              -- detection / segmentation
  model_name             -- yolov8n / yolov8s / yolov8m / yolov8n-seg
  config_json
  normalized_config_json -- 后端校验后的统一训练配置
  resolved_args_json     -- 适配具体模型后的真实训练参数
  selected_metrics_json  -- 用户选择需要输出和展示的指标
  status                 -- pending / running / completed / failed / stopped
  progress
  log_path
  work_dir
  error_message
  started_at
  finished_at
  created_at
```

训练指标表建议使用通用 key-value 结构，不要把字段写死。这样后续新增指标时不需要改表结构。

```text
training_metrics
  id
  training_job_id
  epoch
  step
  split                 -- train / val / test
  metric_key            -- train_loss / map50 / miou / dice 等
  metric_value
  metric_unit           -- percent / ratio / seconds / count，可为空
  created_at
```

训练结果原始文件仍保留在 `storage/runs/job_xxx/`，MySQL 中只写入用户选择展示和用于检索的指标。这样既能避免页面输出过多指标，也能保留完整训练产物用于排查。

模型版本表：

```text
model_versions
  id
  training_job_id
  name
  model_name
  model_path
  onnx_path
  metrics_json
  created_by
  created_at
```

训练目录：

```text
storage/runs/job_001/
  config.yaml
  dataset.yaml
  log.txt
  results.csv
  weights/
    best.pt
    last.pt
  report.json
```

YOLOv8 检测训练命令示例：

```bash
yolo detect train model=yolov8n.pt data=dataset.yaml epochs=50 imgsz=640 batch=16 device=0 project=storage/runs name=job_001
```

Python 调用示例：

```python
from ultralytics import YOLO

model = YOLO("yolov8n.pt")
model.train(
    data="storage/exports/version_001/dataset.yaml",
    epochs=50,
    imgsz=640,
    batch=16,
    device=0,
    project="storage/runs",
    name="job_001",
)
```

### 5.6.1 部署服务器训练调用方式

网页不会直接把参数传给训练命令。正确流程是：

```text
前端训练配置表单
  -> POST /api/training/jobs
  -> 后端校验参数并保存 training_job
  -> Redis/Celery 投递 job_id
  -> 部署服务器上的 Celery worker 读取 job_id
  -> worker 从 MySQL 读取配置，从 storage/ 或 MinIO 读取数据集版本
  -> 模型适配器生成真实训练参数
  -> 调用对应模型训练代码
```

如果后端 API 服务和训练服务部署在同一台服务器，Celery worker 可以直接访问本地 `storage/`。如果训练服务部署在独立 GPU 服务器，推荐使用以下方式之一：

- 后端、worker、前端共享同一个 MinIO / NAS 文件存储。
- 后端导出数据集版本到对象存储，worker 根据 `dataset_version.export_path` 下载或挂载数据。
- 训练完成后，worker 将 `best.pt`、`last.pt`、`results.csv`、`log.txt` 写回共享存储，并更新 MySQL。

### 5.6.2 模型参数适配层

不同模型支持的参数不一致，不能把前端表单参数原样拼接到训练命令。需要增加模型适配层：

```text
统一训练配置 TrainingConfig
  -> 参数校验
  -> 模型能力查询 ModelSpec
  -> 参数映射 ModelAdapter
  -> 真实训练调用
```

统一训练配置示例：

```json
{
  "task_type": "detection",
  "model_name": "yolov8n",
  "dataset_version_id": 1,
  "epochs": 50,
  "batch_size": 16,
  "image_size": 640,
  "learning_rate": 0.001,
  "optimizer": "auto",
  "device": "cuda:0",
  "augmentations": ["flip", "mosaic"],
  "selected_metrics": ["train_loss", "val_loss", "precision", "recall", "map50", "map5095"]
}
```

模型能力描述示例：

```json
{
  "model_name": "yolov8n",
  "task_type": "detection",
  "supported_params": {
    "epochs": { "type": "int", "min": 1, "max": 500 },
    "batch_size": { "type": "int", "choices": [4, 8, 16, 32, 64] },
    "image_size": { "type": "int", "choices": [320, 416, 512, 640, 1024] },
    "learning_rate": { "type": "float", "min": 0.000001, "max": 1.0 },
    "optimizer": { "type": "string", "choices": ["auto", "SGD", "Adam", "AdamW"] },
    "device": { "type": "string" }
  },
  "unsupported_params_policy": "reject"
}
```

适配策略：

- 前端根据 `GET /api/training/model-specs/{model_name}` 动态渲染参数表单。
- 后端再次校验参数，前端校验只用于体验，不能作为安全边界。
- 对模型不支持的参数，默认返回 400 错误并提示用户；不要静默传入训练命令。
- 对可忽略的增强参数，可以在适配器里显式记录为 `ignored_params`，并在页面提示。
- 所有最终传给训练进程的参数保存到 `training_jobs.resolved_args_json`，便于复现实验。

适配器目录建议：

```text
backend/app/training/
  adapters/
    base.py
    yolo_detection.py
    yolo_segmentation.py
    unet_segmentation.py
  specs/
    yolov8n.detection.json
    yolov8n-seg.segmentation.json
```

适配器接口示例：

```python
class ModelAdapter:
    model_name: str
    task_type: str

    def validate(self, config: dict) -> dict:
        """返回规范化配置；不支持的参数必须报错或显式记录。"""

    def build_train_args(self, config: dict) -> dict:
        """把统一配置映射为具体训练库支持的参数。"""

    def train(self, args: dict) -> None:
        """调用真实模型训练逻辑。"""
```

## 5.7 训练监控模块

前端需要展示：

- 当前任务状态。
- 当前 epoch。
- 总进度。
- 用户选择的训练指标。
- 实时日志。
- 训练耗时。
- 错误信息。

指标选择交互：

- 创建训练任务时提供“训练指标选择”下拉框。
- 下拉框默认收起，点击后展开具体指标。
- 按任务类型和模型能力展示可选指标。
- 用户只选择需要查看和报告输出的指标。
- 后端只把用户选择的指标写入标准化 `training_metrics` 表和结果报告。
- 训练框架原始输出仍保存在 `results.csv`、`metrics.json` 或日志文件中，方便后续排查。

目标检测建议指标：

```text
loss:
  train/box_loss
  train/cls_loss
  train/dfl_loss
  val/box_loss
  val/cls_loss
  val/dfl_loss

precision_recall:
  precision
  recall
  f1_score

map:
  map50
  map5095
  map_small
  map_medium
  map_large

confusion:
  true_positive
  false_positive
  false_negative
  per_class_precision
  per_class_recall
  per_class_f1

performance:
  epoch_time
  inference_time
  gpu_memory
  gpu_utilization
```

图像分割建议指标：

```text
loss:
  train/loss
  val/loss
  mask_loss

overlap:
  miou
  mean_dice
  per_class_iou
  per_class_dice

boundary:
  boundary_f1
  hausdorff_distance

pixel:
  pixel_accuracy
  mean_pixel_accuracy

performance:
  epoch_time
  inference_time
  gpu_memory
  gpu_utilization
```

指标适配规则：

- 每个模型适配器声明 `supported_metrics`。
- 前端根据模型能力动态展示指标下拉项。
- 用户提交的 `selected_metrics` 必须是 `supported_metrics` 的子集。
- 如果某模型训练框架不能直接输出某指标，适配器可以提供二次计算逻辑；不能计算时应禁止选择。
- 指标统一使用 `metric_key` 存储，页面负责把 key 显示为中文名称。

推荐实现：

- MVP：前端轮询 `GET /api/training/jobs/{job_id}` 和 `GET /api/training/jobs/{job_id}/metrics`。
- 进阶：使用 SSE 或 WebSocket 推送日志和指标。

SSE 事件示例：

```json
{
  "type": "metric",
  "epoch": 12,
  "train_loss": 0.342,
  "val_loss": 0.488,
  "map50": 0.742,
  "map5095": 0.516
}
```

## 5.8 模型仓库模块

功能：

- 查看所有模型版本。
- 查看模型来源训练任务。
- 查看模型指标。
- 下载 best.pt。
- 下载 last.pt。
- 可选导出 ONNX。
- 模型版本对比。

模型版本详情：

```text
模型名称
任务类型
训练数据集版本
训练配置
最终指标
模型文件路径
创建时间
创建人
```

## 5.9 Agent 模块

Agent 使用 DeepSeek API，但只能只读分析，不能执行平台操作。

后端必须规范 Agent 的输入、输出和权限边界。前端不能直接调用 DeepSeek，也不能直接信任 Agent 的自然语言结果。

Agent 能做：

- 解释数据集质量报告。
- 分析类别分布是否均衡。
- 根据数据集规模推荐模型和超参数。
- 分析训练日志。
- 解释 loss、mAP、IoU 走势。
- 给出训练改进建议。
- 生成训练配置草案。

Agent 不能做：

- 创建训练任务。
- 启动训练。
- 停止训练。
- 删除数据集。
- 修改标注。
- 覆盖训练配置。
- 导出数据集。
- 部署模型。

Agent 只读工具：

```text
get_dataset_summary(dataset_id)
get_annotation_quality_report(dataset_id)
get_training_job_summary(job_id)
get_training_logs(job_id)
get_model_metrics(model_id)
recommend_training_config(dataset_id, task_type)
```

Agent 请求示例：

```json
{
  "message": "为什么我的 mAP 上不去？",
  "dataset_id": "demo-dataset",
  "training_job_id": "latest",
  "context": {
    "current_page": "training-monitor"
  }
}
```

Agent 返回配置草案示例：

```json
{
  "type": "training_config_suggestion",
  "config": {
    "task_type": "detection",
    "model": "yolov8s",
    "epochs": 80,
    "batch": 16,
    "imgsz": 640,
    "learning_rate": 0.001
  },
  "reason": "类别不均衡较明显，建议使用更稳定的 yolov8s 并增加训练轮数。"
}
```

前端可以展示“应用配置”按钮，但执行动作必须由普通用户确认，且由普通后端接口完成，不由 Agent 直接调用。

Agent 回答规范：

- 后端系统提示词固定约束 Agent 身份、可用上下文、禁止事项和输出格式。
- 后端需要把数据集统计、质量检查、训练日志、模型指标整理成结构化上下文后再传给 Agent。
- Agent 不能编造没有出现在上下文中的图片数、类别数、训练指标和模型结果。
- Agent 返回内容必须包含 `summary`、`findings`、`recommendations`、`risk_level`、`needs_confirmation`。
- `needs_confirmation` 只能用于提示用户确认后走普通业务接口，Agent 本身不能执行。
- 后端应对 Agent 返回做解析和校验；不符合格式时返回兜底文本，并记录原始响应。

建议的 Agent JSON 输出结构：

```json
{
  "summary": "当前数据集类别分布不均衡，训练 mAP 提升变慢。",
  "findings": [
    {
      "level": "warning",
      "title": "少数类样本不足",
      "detail": "其他 类别数量明显少于 目标A，可能导致召回率偏低。"
    }
  ],
  "recommendations": [
    {
      "action": "增加少数类样本或使用类别均衡采样",
      "reason": "减少类别不均衡对 mAP 和召回率的影响。"
    }
  ],
  "risk_level": "medium",
  "needs_confirmation": false
}
```

## 6. 后端 API 设计

### 6.1 认证与用户

```text
POST /api/auth/login
POST /api/auth/logout
GET  /api/me

GET  /api/users
POST /api/users
PUT  /api/users/{user_id}
```

### 6.2 项目

```text
POST /api/projects
GET  /api/projects
GET  /api/projects/{project_id}
PUT  /api/projects/{project_id}
```

### 6.3 数据集与图片

```text
POST /api/datasets
GET  /api/datasets/{dataset_id}
GET  /api/datasets/{dataset_id}/summary

POST /api/datasets/{dataset_id}/images
POST /api/datasets/{dataset_id}/import-archive
GET  /api/dataset-imports/{import_id}
GET  /api/datasets/{dataset_id}/images
GET  /api/images/{image_id}
GET  /api/images/{image_id}/file
```

### 6.4 标签与标注

```text
GET  /api/datasets/{dataset_id}/labels
POST /api/datasets/{dataset_id}/labels
PUT  /api/labels/{label_id}
DELETE /api/labels/{label_id}
POST /api/labels/{label_id}/migrate

GET  /api/images/{image_id}/annotations
PUT  /api/images/{image_id}/annotations
```

### 6.5 数据集质量与导出

```text
POST /api/datasets/{dataset_id}/quality-check
POST /api/datasets/{dataset_id}/versions
POST /api/dataset-versions/{version_id}/export-yolo
POST /api/dataset-versions/{version_id}/export-coco
```

### 6.6 训练

```text
POST /api/training/jobs
GET  /api/training/jobs
GET  /api/training/jobs/{job_id}
GET  /api/training/model-specs
GET  /api/training/model-specs/{model_name}
GET  /api/training/metric-specs
POST /api/training/jobs/{job_id}/start
POST /api/training/jobs/{job_id}/stop
GET  /api/training/jobs/{job_id}/metrics
GET  /api/training/jobs/{job_id}/logs
GET  /api/training/jobs/{job_id}/events
```

### 6.7 模型

```text
GET /api/models
GET /api/models/{model_id}
GET /api/models/{model_id}/download
POST /api/models/{model_id}/export-onnx
```

### 6.8 Agent

```text
POST /api/agent/chat
POST /api/agent/recommend-config
POST /api/agent/analyze-training
POST /api/agent/check-annotations
```

所有 Agent 接口必须只读。

## 7. 前端页面结构

推荐路由：

```text
/
  仪表盘首页

/projects
  项目列表

/projects/:projectId/datasets
  数据集管理

/datasets/:datasetId/annotate
  标注工作台

/datasets/:datasetId/quality
  标注质量检查

/training/create
  创建训练任务

/training/:jobId/monitor
  训练监控

/training/:jobId/result
  训练结果

/models
  模型仓库

/agent
  AI 助手中心
```

页面映射：

| 页面 | 核心功能 |
|---|---|
| 仪表盘 | 项目数、数据集数、标注进度、训练任务状态 |
| 项目管理 | 创建项目、成员管理、项目统计 |
| 数据集管理 | 上传图片、上传数据集压缩包、查看图片列表、标注状态 |
| 标注工作台 | bbox、多边形、标签、保存、导出 |
| 质量检查 | 空标注、异常框、类别分布、Agent 解释 |
| 创建训练任务 | 选择数据集版本、模型、超参数 |
| 训练监控 | 进度、日志、loss、mAP、IoU |
| 训练结果 | 指标、模型下载、训练报告 |
| 模型仓库 | 模型版本、来源任务、指标对比 |
| Agent | 只读问答、建议、诊断 |

## 8. 目录结构建议

```text
vision-train-studio/
  frontend/
    src/
      api/
      components/
      views/
      stores/
      router/
      utils/
    package.json

  backend/
    app/
      main.py
      core/
        config.py
        security.py
      db/
        session.py
        models.py
      api/
        auth.py
        projects.py
        datasets.py
        annotations.py
        training.py
        models.py
        agent.py
      services/
        dataset_service.py
        dataset_import_service.py
        annotation_service.py
        export_service.py
        training_service.py
        agent_service.py
      workers/
        celery_app.py
        training_tasks.py
      training/
        yolo_train.py
        segmentation_train.py
        adapters/
          base.py
          yolo_detection.py
          yolo_segmentation.py
          unet_segmentation.py
        specs/
          yolov8n.detection.json
          yolov8n-seg.segmentation.json
    requirements.txt

  storage/
    uploads/
    exports/
    runs/
    models/
```

## 9. 真实训练实现细节

### 9.1 Celery 任务设计

```text
train_detection_job(job_id)
  1. 查询 training_job
  2. 查询 dataset_version
  3. 确认 YOLO 导出目录存在
  4. 更新 job.status = running
  5. 调用 YOLO 训练
  6. 周期性解析 results.csv
  7. 写 training_metrics
  8. 成功后保存 model_version
  9. 失败后写 error_message
```

### 9.2 训练状态流转

```text
pending -> running -> completed
pending -> running -> failed
pending -> running -> stopped
```

### 9.3 错误处理

需要明确记录：

- 数据集导出失败。
- dataset.yaml 不存在。
- 标注为空。
- 类别数为 0。
- GPU 不可用。
- 显存不足。
- YOLO 训练进程异常退出。
- 权重文件未生成。

## 10. 分割任务扩展

第二阶段建议先做 YOLOv8-seg：

优点：

- 与目标检测同属 Ultralytics 体系。
- 数据导出、训练监控、模型仓库逻辑可以复用。
- 更适合快速交付。

后续再扩展 U-Net / SegFormer：

- 需要 mask 生成。
- 需要自定义 Dataset。
- 需要 mIoU、Dice 等分割指标。
- 更贴合深度学习课程内容。

分割导出可以优先支持 COCO segmentation。

## 11. 开发阶段规划

### 阶段 1：基础工程

目标：

- 搭建 Vue3 项目。
- 搭建 FastAPI 项目。
- 连接 MySQL。
- 实现统一登录、管理员权限和普通用户权限。
- 完成基础页面布局。

交付：

- 可登录。
- 管理员和普通用户看到对应菜单。
- `/api/health` 正常。

### 阶段 2：数据集与图片上传

目标：

- 创建项目。
- 创建数据集。
- 上传图片。
- 上传符合规范的数据集压缩包。
- 校验压缩包目录结构并生成导入报告。
- 图片元信息入库。
- 图片列表展示。

交付：

- 能上传真实图片。
- 能导入符合规范的数据集压缩包。
- 前端能查看图片。

### 阶段 3：标注闭环

目标：

- Fabric.js 加载真实图片。
- 保存 bbox 标注到 MySQL。
- 重新打开图片加载历史标注。
- 标注状态统计。

交付：

- 普通用户能完成目标检测标注。

### 阶段 4：YOLO 导出

目标：

- 构建数据集版本。
- 导出 YOLO 格式。
- 生成 dataset.yaml。
- 校验坐标和类别。

交付：

- 导出的数据集可以被 YOLO 直接训练。

### 阶段 5：真实训练闭环

目标：

- Celery worker 启动 YOLOv8 训练。
- 训练日志和指标实时更新。
- 训练完成生成 best.pt。
- 模型版本入库。

交付：

- 平台真实训练出模型。

### 阶段 6：Agent 只读分析

目标：

- DeepSeek API 接入后端。
- Agent 读取数据集统计。
- Agent 读取训练日志。
- Agent 给出参数建议和问题诊断。

交付：

- Agent 能解释训练效果和数据问题。
- Agent 不能直接执行操作。

### 阶段 7：分割任务

目标：

- 多边形标注。
- COCO segmentation 导出。
- YOLOv8-seg 训练。
- 分割指标展示。

交付：

- 平台支持图像分割训练闭环。

## 12. 风险与应对

| 风险 | 应对 |
|---|---|
| 真实训练耗时长 | 默认使用 yolov8n，小数据集演示 |
| GPU 不可用 | 支持 CPU 训练，但提示耗时较长 |
| 标注数据不合法 | 导出前做质量检查 |
| 数据集压缩包结构不符合规范 | 导入前做 manifest、目录、图片、标签和标注校验，并输出导入报告 |
| 压缩包路径穿越或恶意文件 | 安全解压，只允许相对路径和白名单后缀 |
| MySQL 环境配置复杂 | 提供初始化 SQL 和 `.env.example` |
| Agent 编造指标 | 只传真实上下文，提示词要求不得编造 |
| Agent 越权 | 后端只暴露只读工具 |
| 前端保存标注坐标不准 | 坐标统一基于原始图片尺寸转换 |
| 分割实现复杂 | 第二阶段优先 YOLOv8-seg |

## 13. 当前最小可交付闭环

最小闭环建议定义为：

```text
管理员创建用户
普通用户创建项目和数据集
普通用户上传图片或导入符合规范的数据集压缩包
普通用户完成或修正标注
普通用户构建 YOLO 数据集版本
普通用户启动 YOLOv8n 真实训练
前端显示训练日志和 mAP
训练完成保存 best.pt
Agent 根据数据集统计和训练日志给出只读建议
```

只要这个闭环跑通，项目就具备完整展示价值。
