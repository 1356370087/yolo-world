"""
知识蒸馏文本-图像数据集专用模块
针对图片-图片文本描述数据集的知识蒸馏优化实现
"""

from .distillation_loss_text import CombinedDistillationLoss
from .distillation_trainer_text import DistillationTrainerText

__all__ = ['CombinedDistillationLoss', 'DistillationTrainerText']

