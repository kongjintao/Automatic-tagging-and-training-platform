# SAM 辅助标注工具（MobileSAM）

面向医学影像 / 通用图片的**交互式半自动标注**：标注员只需**点击目标**或**拖一个粗框**，
MobileSAM 在 50ms 内给出精修掩码与轮廓，替代从零手绘多边形；输出的 polygon / bbox
可直接导入自研训练平台（[Automatic-tagging-and-training-platform](https://github.com/kongjintao/Automatic-tagging-and-training-platform)）人工微调后入库。

## 交互方式与实测指标（Kvasir-SEG 全量 879 图，RTX 4060 Laptop）

| 交互 | 平均 IoU | 中位 IoU | IoU>0.5 占比 | IoU>0.75 占比 | 单次耗时 |
| --- | --- | --- | --- | --- | --- |
| 单点提示（点目标中心） | 0.52 | 0.59 | 55.6% | 37.0% | **48.5 ms** |
| 框提示（拖粗框） | **0.78** | 0.86 | **88.2%** | 79.8% | **47.1 ms** |

> 含编码器全流程耗时。框提示模式下 88% 的样本一次交互即达可用掩码（IoU>0.5），
> 其余样本人工微调即可 —— 相比逐点手绘多边形，交互成本从分钟级降到秒级。

![演示：绿=人工标注真值，橙=SAM 框提示输出](demo_sam_annotate.png)

## 快速开始

```bash
pip install ultralytics   # 含 SAM 支持
python sam_annotate.py --image demo.jpg --mode box --bbox 120,80,540,430
# 输出: annotation.json（polygon/bbox）+ mask.png
```

作为库调用：

```python
from sam_annotate import SamAnnotator
ann = SamAnnotator()                        # mobile_sam.pt (~40MB)
r = ann.box_prompt("demo.jpg", 120, 80, 540, 430)
print(r["bbox"], len(r["polygon"]))         # 掩码轮廓多边形，可直接入库
```

## 文件说明

- `sam_annotate.py` —— CLI + 库（点提示 / 框提示两种交互）
- `eval_sam.py` / `eval_sam_box.py` —— 上面两张指标表的全量复现脚本
- `eval_result.json` / `eval_result_box.json` —— 原始评测数据
- `demo_sam_annotate.png` —— 三组对比演示（绿=真值掩码，橙=SAM 输出+提示框）

## 设计要点

- 选 **MobileSAM**（图像编码器仅 ~5M 参数）而非原版 SAM：消费级 8G 显卡即可实时交互
- 掩码 → 简化 polygon（等距抽点 40 个），与 YOLO / 分割标注格式兼容
- 评测以真值掩码中心 / 真值外接框模拟人工点击与拖框，指标可完全复现
