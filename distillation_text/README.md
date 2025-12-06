# 知识蒸馏 - Text-Image数据集专用版本

## 概述

本模块专门针对图片-图片文本描述数据集（text_image）的知识蒸馏进行优化。相比原始版本，针对text_image数据集的特点进行了多项改进，以提升知识蒸馏的效果。

## 主要改进点

### 1. 损失权重优化
- **特征蒸馏权重**：从2.0提升到3.0，更注重中间层特征的传递
- **响应蒸馏权重**：从1.0提升到1.5，更注重输出层的知识传递
- **关系蒸馏权重**：从0.5提升到1.0，更注重特征间关系的保持
- **硬标签权重**：从0.5提升到0.7，更注重原始标签的学习
- **蒸馏温度**：从3.0提升到4.0，使软标签更平滑

### 2. 文本嵌入蒸馏
- 新增文本嵌入蒸馏损失，专门处理text_image数据集中的文本特征
- 使用余弦相似度和MSE损失，确保学生模型学习到教师模型的文本表示能力
- 可配置的文本嵌入权重（默认0.5）

### 3. 自适应权重调度
- 针对text_image数据集优化的权重调度策略
- 早期阶段更注重硬标签学习，后期更注重知识蒸馏
- 更温和的渐进式蒸馏衰减

### 4. 特征提取优化
- 专门处理text_image数据集的文本特征
- 确保文本特征正确传递到C2fAttn和WorldDetect层
- 返回文本特征用于文本嵌入蒸馏

## 文件结构

```
distillation_text/
├── __init__.py                    # 包初始化文件
├── distillation_loss_text.py      # 针对text_image优化的损失函数
├── distillation_trainer_text.py  # 针对text_image优化的训练器
└── README.md                      # 本文件

train_distillation_text.py         # Text-Image数据集专用训练脚本
```

## 使用方法

### 基本用法

```bash
python train_distillation_text.py \
    --teacher path/to/teacher.pt \
    --student yolov8s-worldv2.pt \
    --data path/to/data.yaml \
    --epochs 300 \
    --batch 16
```

### 参数说明

#### 必需参数
- `--teacher`: 教师模型路径（.pt文件）
- `--student`: 学生模型（默认：yolov8s-worldv2.pt）
- `--data`: 数据集配置文件路径（YAML文件，会自动查找同目录下的JSON文件）

#### 蒸馏参数（针对text_image优化）
- `--alpha_feature`: 特征蒸馏损失权重（默认：3.0）
- `--alpha_response`: 响应蒸馏损失权重（默认：1.5）
- `--alpha_relation`: 关系蒸馏损失权重（默认：1.0）
- `--alpha_hard`: 原始损失权重（默认：0.7）
- `--temperature`: 蒸馏温度（默认：4.0）
- `--text_embedding_weight`: 文本嵌入蒸馏损失权重（默认：0.5）
- `--adaptive_weight_schedule`: 使用自适应权重调度（默认：True）

#### 训练参数
- `--epochs`: 训练轮次（默认：300）
- `--batch`: 批量大小（默认：16）
- `--imgsz`: 训练图像尺寸（默认：640）
- `--device`: 训练设备（默认：'3'）
- 其他标准训练参数...

## 数据格式要求

数据配置应遵循Ultralytics官方格式：

```python
data = {
    "train": {
        "yolo_data": ["Objects365.yaml"],
        "grounding_data": [
            {
                "img_path": "flickr30k/images",
                "json_file": "flickr30k/final_flickr_separateGT_train.json",
            },
        ],
    },
    "val": {"yolo_data": ["lvis.yaml"]},
}
```

`train_distillation_text.py`会自动从YAML文件所在目录查找JSON文件，并构建上述格式的数据配置。

## 与原版本的对比

| 特性 | 原版本 | Text-Image专用版本 |
|------|--------|-------------------|
| 数据集格式 | image / text_image | text_image专用 |
| 特征蒸馏权重 | 2.0 | 3.0 |
| 响应蒸馏权重 | 1.0 | 1.5 |
| 关系蒸馏权重 | 0.5 | 1.0 |
| 硬标签权重 | 0.5 | 0.7 |
| 蒸馏温度 | 3.0 | 4.0 |
| 文本嵌入蒸馏 | ❌ | ✅ |
| 自适应权重调度 | 基础版本 | 优化版本 |

## 预期效果

使用本模块进行text_image数据集的知识蒸馏，预期可以：
- 提升知识蒸馏模型的精度（相比原版本）
- 更好地学习文本-图像关联特征
- 更稳定的训练过程
- 更快的收敛速度

## 注意事项

1. 确保数据集中包含JSON格式的文本描述文件
2. 文本嵌入蒸馏会增加一定的计算开销
3. 建议使用较大的batch size以充分利用文本特征
4. 可以根据实际情况调整损失权重参数

## 故障排除

### 问题：找不到JSON文件
**解决方案**：确保JSON文件与YAML文件在同一目录下

### 问题：文本特征形状不匹配
**解决方案**：检查数据集的文本嵌入维度是否一致

### 问题：训练精度下降
**解决方案**：
1. 尝试降低蒸馏权重，提高硬标签权重
2. 检查教师模型是否适合作为蒸馏源
3. 调整学习率和训练轮次

