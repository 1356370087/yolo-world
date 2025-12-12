"""
知识蒸馏损失函数模块 - 图片-图片文本描述数据集专用版本
优化重点：引入空间注意力蒸馏以恢复 Vision-Language 对齐能力
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class AttentionDistillationLoss(nn.Module):
    """
    【新增】空间注意力蒸馏损失
    计算特征图的空间激活分布（Attention Map），迫使学生关注与教师相同的图像区域。
    这对于 YOLO-World 这种依赖语义对齐的模型至关重要。
    """
    def __init__(self):
        super().__init__()

    def forward(self, student_features, teacher_features):
        """
        Args:
            student_features: List[Tensor], shapes like [B, C, H, W]
            teacher_features: List[Tensor], shapes like [B, C, H, W]
        """
        loss = 0.0
        num_feats = len(student_features)

        for s_feat, t_feat in zip(student_features, teacher_features):
            # 1. 调整尺寸对齐 (如果需要)
            if s_feat.shape[-2:] != t_feat.shape[-2:]:
                s_feat = F.interpolate(s_feat, size=t_feat.shape[-2:], mode='bilinear', align_corners=False)

            # 2. 计算空间注意力图 (Spatial Attention Map)
            # 对通道维度求平均或最大值，得到 [B, 1, H, W]
            # 这里使用 pow(2) 强调高激活区域
            s_att = torch.mean(torch.pow(s_feat, 2), dim=1)
            t_att = torch.mean(torch.pow(t_feat, 2), dim=1)

            # 3. L2 归一化 (使得注意力分布具有可比性，不受特征数值大小影响)
            s_att_norm = F.normalize(s_att.view(s_att.size(0), -1), p=2, dim=1)
            t_att_norm = F.normalize(t_att.view(t_att.size(0), -1), p=2, dim=1)

            # 4. 计算 MSE
            loss += F.mse_loss(s_att_norm, t_att_norm)

        return loss / num_feats

class FeatureDistillationLoss(nn.Module):
    """
    特征蒸馏损失 (保持基本不变，建议降低权重)
    """
    def __init__(self, student_channels, teacher_channels):
        super().__init__()
        # 创建通道对齐层
        self.align_modules = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(s_ch, t_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(t_ch)
            ) for s_ch, t_ch in zip(student_channels, teacher_channels)
        ])

    def forward(self, student_features, teacher_features):
        loss = 0.0
        num_features = len(student_features)

        for i, (s_feat, t_feat) in enumerate(zip(student_features, teacher_features)):
            if i >= len(self.align_modules): continue

            # 对齐学生特征
            s_feat_aligned = self.align_modules[i](s_feat)

            if s_feat_aligned.shape[-2:] != t_feat.shape[-2:]:
                s_feat_aligned = F.interpolate(s_feat_aligned, size=t_feat.shape[-2:], mode='bilinear', align_corners=False)

            # 使用简单的 MSE，去除过于复杂的 attention (已在 AttentionDistillationLoss 中单独处理)
            loss += F.mse_loss(s_feat_aligned, t_feat)

        return loss / num_features

class ResponseDistillationLoss(nn.Module):
    """
    响应蒸馏损失 (分类和回归)
    """
    def __init__(self, temperature=3.0, alpha_cls=1.0, alpha_box=1.0, alpha_dfl=1.0):
        super().__init__()
        self.temperature = temperature
        self.alpha_cls = alpha_cls
        self.alpha_box = alpha_box
        self.alpha_dfl = alpha_dfl

    def forward(self, student_outputs, teacher_outputs):
        s_cls, s_box, s_dfl = student_outputs
        t_cls, t_box, t_dfl = teacher_outputs

        losses = {}

        # 1. 分类损失 (KL Div)
        if self.alpha_cls > 0 and s_cls.numel() > 0:
            s_cls_soft = F.log_softmax(s_cls / self.temperature, dim=-1)
            t_cls_soft = F.softmax(t_cls / self.temperature, dim=-1)
            loss_cls = F.kl_div(s_cls_soft, t_cls_soft, reduction='batchmean') * (self.temperature ** 2)
            losses['cls_distill'] = loss_cls * self.alpha_cls

        # 2. BBox 损失 (Smooth L1) - 只计算教师预测置信度较高的地方可能更好，但这里做全量简单蒸馏
        if self.alpha_box > 0 and s_box.numel() > 0:
            loss_box = F.smooth_l1_loss(s_box, t_box, reduction='mean')
            losses['box_distill'] = loss_box * self.alpha_box

        # 3. DFL 损失
        if self.alpha_dfl > 0 and s_dfl is not None and t_dfl is not None:
            s_dfl_soft = F.log_softmax(s_dfl / self.temperature, dim=-1)
            t_dfl_soft = F.softmax(t_dfl / self.temperature, dim=-1)
            loss_dfl = F.kl_div(s_dfl_soft, t_dfl_soft, reduction='batchmean') * (self.temperature ** 2)
            losses['dfl_distill'] = loss_dfl * self.alpha_dfl

        return losses

class CombinedDistillationLoss(nn.Module):
    """
    组合蒸馏损失 - Text-Image 优化版
    """
    def __init__(
        self,
        student_channels,
        teacher_channels,
        temperature=4.0,
        alpha_feature=1.0,   # 降低
        alpha_response=2.0,  # 提高
        alpha_attention=1.0, # 新增
        alpha_relation=0.0   # 可选，这里用 Attention 替代了 Relation
    ):
        super().__init__()

        self.alpha_feature = alpha_feature
        self.alpha_response = alpha_response
        self.alpha_attention = alpha_attention
        self.alpha_relation = alpha_relation

        if alpha_feature > 0:
            self.feature_distill = FeatureDistillationLoss(student_channels, teacher_channels)

        if alpha_response > 0:
            self.response_distill = ResponseDistillationLoss(temperature=temperature)

        # 【新增】注意力蒸馏
        if alpha_attention > 0:
            self.attention_distill = AttentionDistillationLoss()

    def forward(self, student_data, teacher_data):
        losses = {}
        total_distill_loss = 0.0

        # 1. 特征蒸馏 (数值逼近)
        if self.alpha_feature > 0:
            l_feat = self.feature_distill(student_data['features'], teacher_data['features'])
            losses['feature_distill'] = l_feat * self.alpha_feature
            total_distill_loss += losses['feature_distill']

        # 2. 注意力蒸馏 (关注点对齐 - 核心改进)
        if self.alpha_attention > 0:
            l_att = self.attention_distill(student_data['features'], teacher_data['features'])
            losses['attention_distill'] = l_att * self.alpha_attention
            total_distill_loss += losses['attention_distill']

        # 3. 响应蒸馏 (输出头)
        if self.alpha_response > 0:
            l_resp = self.response_distill(student_data['outputs'], teacher_data['outputs'])
            for k, v in l_resp.items():
                losses[k] = v
                total_distill_loss += v

        losses['total_distill'] = total_distill_loss
        return losses