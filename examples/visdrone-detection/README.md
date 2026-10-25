# examples/visdrone-detection · 无人机视角小目标检测

VisDrone-DET 数据集上的 YOLOv8n 检测实验：官方 CSV 行格式标注清洗 → YOLO 格式转换（剔除忽略区域 / 无效框）→ 9:1 划分（6,317 训练 / 702 验证）→ 50 epoch 微调 → 分类别指标分析。

## 实测结果（RTX 4060 Laptop, imgsz 640, 50 epoch）

| 指标 | 数值 |
| --- | --- |
| mAP50 | 22.4% |
| mAP50-95 | 13.0% |
| Precision / Recall | 0.354 / 0.256 |

分类别 mAP50：car **64.4%** · van **39.6%** · pedestrian 30.1% · truck 23.6% · motor 21.1% · bus 18.3% · people 10.4% · tricycle 6.7% · awning-tricycle 4.7% · bicycle 4.6%

> 典型小目标瓶颈：车辆类（框较大）显著优于行人 / 自行车等极小目标（640px 输入下仅数像素），改进方向为高分辨率推理、切片推理（SAHI）或小目标数据增强。

## 复现

```bash
# 1. 数据：Kaggle hetorex/visdrone（VisDrone-DET train+val 7019 图）
#    https://www.kaggle.com/datasets/hetorex/visdrone
# 2. 转换标注与划分
python convert.py      # 需修改脚本内 SRC/DST 路径
# 3. 训练（约 90s/epoch @ RTX 4060 Laptop）
python train.py
# 4. 验证与分类别指标
python val.py
```

## 文件

- `convert.py` — VisDrone 原始标注 → YOLO 格式 + 9:1 划分
- `train.py` — YOLOv8n 训练（Windows 需 `__main__` 保护）
- `val.py` — 最终验证 + 分类别 mAP 输出

数据集与模型权重不入库；模型可从作者作品集下载：kongjintao.xin/det-visdrone.html
