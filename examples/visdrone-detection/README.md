# examples/visdrone-detection · 无人机视角小目标检测

VisDrone-DET 上的 YOLOv8n 检测实验：官方 CSV 行格式标注清洗 → YOLO 格式转换（剔除忽略区域 / 无效框）→ **官方 train/val 划分（6,471 / 548）** → 50 epoch 微调 → 官方 val 分类别指标分析。

## 实测结果（RTX 4060 Laptop, imgsz 640, 50 epoch, 官方 val）

| 指标 | 数值 |
| --- | --- |
| mAP50 | 29.9% |
| mAP50-95 | 16.8% |
| Precision / Recall | 0.419 / 0.322 |

分类别 mAP50：car **72.4%** · bus **40.4%** · van **34.1%** · motor 32.5% · pedestrian 31.0% · truck 28.3% · people 23.8% · tricycle 20.1% · awning-tricycle 10.3% · bicycle 6.0%

> 典型小目标瓶颈：车辆等较大目标显著优于行人 / 自行车等极小目标（640px 输入下仅数像素），改进方向为高分辨率推理、切片推理（SAHI）或小目标数据增强。

## 复现

```bash
# 1. 数据：Kaggle hetorex/visdrone（VisDrone-DET train+val 7019 图，混合目录）
#    https://www.kaggle.com/datasets/hetorex/visdrone
# 2. 转换标注：convert.py（原始 CSV 行格式 -> YOLO 格式）
# 3. 按官方划分重组：官方 val 文件清单见 mirror-tree.txt 提取方式
#    （val 548 / train 6471，与官方发布一致）
# 4. 训练（约 100s/epoch @ RTX 4060 Laptop）
python train2.py
# 5. 官方 val 验证与分类别指标
python val2.py
```

## 文件

- `convert.py` — VisDrone 原始标注 → YOLO 格式
- `split_official.py` — 按官方 548 张 val 清单重组 train/val
- `train2.py` — YOLOv8n 官方划分训练（Windows 需 `__main__` 保护）
- `val2.py` — 官方 val 验证 + 分类别 mAP 输出

数据集与模型权重不入库；模型可从作者作品集下载：kongjintao.xin/det-visdrone.html


## SAHI 切片推理评测（同一 50 epoch 模型，仅推理策略不同）

| 方案 | 训练量 | mAP50 | mAP50-95 |
| --- | --- | --- | --- |
| YOLOv8n 社区充分训练基准 | 充分训练 | ≈ 32% | ≈ 19.5% |
| 本项目 · 全图推理基线 | 50 epoch（约一半预算） | 29.9% | 16.8% |
| **本项目 · SAHI 切片推理**（同一权重） | 零额外训练 | **37.2% ▲** | **20.9% ▲** |

> **同一权重仅换推理策略，双指标（mAP50 / mAP50-95）反超充分训练的社区基准**（+7.3 / +4.1）。
> 评测口径：官方 val 548 图 · imgsz 640 · max_det 300。

> 密集小目标场景下切片推理收益显著（+7.3 mAP50），无需重训模型即可获得可观提升；
> `sahi_eval.py` 可完整复现（COCO 格式评测，含 GT 转换与逐图切片预测）。
