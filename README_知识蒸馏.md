# YOLO-World 知识蒸馏说明

本文档对应 `train_distillation.py` 的 image-only 蒸馏流程。

## 核心语义

- `image-only` 指数据集中没有 grounding / caption 文本样本，不代表训练时不使用文本条件。
- YOLO-World 蒸馏仍然需要类别文本嵌入 `txt_feats`，优先使用 batch 内已有文本特征；缺失时会根据 `data.yaml` 里的类别名自动生成。
- image-only 路径下的响应蒸馏默认只做 `cls + dfl`。
- 关系蒸馏默认关闭，优先换取显存和速度。

## 当前默认策略

| 参数 | 默认值 | 说明 |
|---|---:|---|
| `alpha_feature` | `2.0` | 特征蒸馏权重 |
| `alpha_response` | `1.0` | 响应蒸馏权重 |
| `alpha_relation` | `0.0` | 关系蒸馏默认关闭 |
| `alpha_hard` | `0.5` | 硬标签损失权重 |
| `temperature` | `3.0` | 蒸馏温度 |
| `use_attention` | `True` | 特征蒸馏中启用 attention |
| `progressive_distill` | `True` | 蒸馏权重随训练进度衰减 |

## 训练流程修正点

- student 每个 batch 只前向一次，预测结果同时用于硬标签 loss 和蒸馏 loss。
- teacher 每个 batch 只前向一次，并且与 student 使用同一份 `txt_feats`。
- 特征蒸馏使用 forward hook 捕获目标层特征，不再手工遍历网络。
- warmup 恢复为与上游一致的插值逻辑。
- 实时 loss 曲线默认每 10 个 epoch 更新一次，最后一轮额外更新一次。

## 命令示例

### 基础训练

```bash
python train_distillation.py \
  --teacher runs/detect/train/weights/best.pt \
  --student yolov8n-worldv2-student.yaml \
  --data data.yaml \
  --epochs 300 \
  --batch 16 \
  --imgsz 640 \
  --device 0
```

### 更快的默认推荐

```bash
python train_distillation.py \
  --teacher runs/detect/train/weights/best.pt \
  --student yolov8n-worldv2-student.yaml \
  --data data.yaml \
  --epochs 300 \
  --batch 16 \
  --alpha_feature 2.0 \
  --alpha_response 1.0 \
  --alpha_relation 0.0 \
  --alpha_hard 0.5 \
  --temperature 3.0 \
  --device 0
```

### 显式开启轻量关系蒸馏

```bash
python train_distillation.py \
  --teacher runs/detect/train/weights/best.pt \
  --student yolov8n-worldv2-student.yaml \
  --data data.yaml \
  --alpha_relation 0.3 \
  --device 0
```

## 布尔开关

入口脚本已改为 `argparse.BooleanOptionalAction`，可以显式关闭默认开启的功能。

### 可用开关

- `--amp` / `--no-amp`
- `--use-attention` / `--no-use-attention`
- `--progressive-distill` / `--no-progressive-distill`
- `--plots` / `--no-plots`
- `--val` / `--no-val`

### 示例

```bash
python train_distillation.py \
  --teacher runs/detect/train/weights/best.pt \
  --student yolov8n-worldv2-student.yaml \
  --data data.yaml \
  --no-use-attention \
  --no-plots \
  --no-val \
  --device 0
```

```bash
python train_distillation.py \
  --teacher runs/detect/train/weights/best.pt \
  --student yolov8n-worldv2-student.yaml \
  --data data.yaml \
  --no-amp \
  --no-progressive-distill \
  --device 0
```

## 参数建议

### 想优先提速

- 保持 `alpha_relation=0.0`
- 如显存仍然紧张，可加 `--no-use_attention`
- 适当提高 `--workers`

### 想增强蒸馏强度

- 先调整 `alpha_feature` 和 `alpha_response`
- 再谨慎尝试 `alpha_relation > 0`
- 当前 image-only 路径不建议依赖 box distillation

## 输出

训练结果默认写入：

```text
runs/distillation/<exp_name>/
```

关键文件：

- `weights/best.pt`
- `weights/last.pt`
- `results.csv`
- `results.png`
- `loss_curves/loss_curves_realtime.png`

## 验证建议

### 静态检查

```bash
python -m py_compile train_distillation.py distillation_trainer.py distillation_loss.py
```

### 关注点

- `train/distill_loss` 已写入训练指标
- `validate()` 不受新增蒸馏项影响
- image-only 蒸馏实际使用类别文本嵌入，而不是零文本占位
- 默认配置下 student 前向次数应从每 batch 2 次降到 1 次

## 说明

- 当前文档只覆盖 image-only 版本。
- `train_distillation_text.py` 属于另一条 text-image 流程，语义与这里不同。
