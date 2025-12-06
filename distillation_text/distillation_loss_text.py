"""
知识蒸馏损失函数模块 - 图片-图片文本描述数据集专用版本
实现多种蒸馏损失以保持高精度，专门针对text_image数据集优化
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FeatureDistillationLoss(nn.Module):
    """
    特征蒸馏损失
    通过蒸馏中间层特征来传递教师模型的表示能力
    """
    def __init__(self, student_channels, teacher_channels, use_attention=True):
        """
        Args:
            student_channels: 学生模型的特征通道数列表
            teacher_channels: 教师模型的特征通道数列表
            use_attention: 是否使用注意力机制增强蒸馏效果
        """
        super().__init__()
        self.use_attention = use_attention
        
        # 创建通道对齐层，将学生特征映射到教师特征空间
        self.align_modules = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(s_ch, t_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(t_ch)
            ) for s_ch, t_ch in zip(student_channels, teacher_channels)
        ])
        
        # 如果使用注意力机制
        if use_attention:
            self.attention_modules = nn.ModuleList([
                nn.Sequential(
                    nn.Conv2d(t_ch, t_ch // 8, kernel_size=1),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(t_ch // 8, t_ch, kernel_size=1),
                    nn.Sigmoid()
                ) for t_ch in teacher_channels
            ])
    
    def forward(self, student_features, teacher_features):
        """
        计算特征蒸馏损失
        
        Args:
            student_features: 学生模型的特征列表 [P3, P4, P5]
            teacher_features: 教师模型的特征列表 [P3, P4, P5]
        
        Returns:
            特征蒸馏损失
        """
        # 处理特征数量不匹配的情况
        if len(student_features) != len(teacher_features):
            import warnings
            warnings.warn(f"特征数量不匹配: {len(student_features)} vs {len(teacher_features)}, 只使用匹配的特征")
            min_len = min(len(student_features), len(teacher_features))
            student_features = student_features[:min_len]
            teacher_features = teacher_features[:min_len]
        
        if len(student_features) == 0:
            return torch.tensor(0.0, device=self.align_modules[0].weight.device if self.align_modules else 'cpu')
        
        loss = 0.0
        num_features = len(student_features)
        
        for i, (s_feat, t_feat) in enumerate(zip(student_features, teacher_features)):
            # 确保不超出align_modules的范围
            if i >= len(self.align_modules):
                import warnings
                warnings.warn(f"特征索引{i}超出align_modules范围，跳过此特征")
                continue
            
            # 对齐学生特征到教师特征空间
            s_feat_aligned = self.align_modules[i](s_feat)
            
            # 调整空间尺寸（如果不匹配）
            if s_feat_aligned.shape[-2:] != t_feat.shape[-2:]:
                s_feat_aligned = F.interpolate(
                    s_feat_aligned, 
                    size=t_feat.shape[-2:], 
                    mode='bilinear', 
                    align_corners=False
                )
            
            # 应用注意力机制
            if self.use_attention and i < len(self.attention_modules):
                attention_map = self.attention_modules[i](t_feat)
                t_feat = t_feat * attention_map
                s_feat_aligned = s_feat_aligned * attention_map
            
            # 计算MSE损失，归一化以稳定训练
            loss += F.mse_loss(
                F.normalize(s_feat_aligned.flatten(2), dim=2),
                F.normalize(t_feat.flatten(2), dim=2)
            )
        
        return loss / num_features


class ResponseDistillationLoss(nn.Module):
    """
    响应蒸馏损失
    蒸馏检测头的输出，包括分类和回归结果
    """
    def __init__(self, temperature=3.0, alpha_cls=1.0, alpha_box=1.0, alpha_dfl=1.0):
        """
        Args:
            temperature: 蒸馏温度，控制软标签的平滑程度
            alpha_cls: 分类蒸馏损失权重
            alpha_box: 边界框蒸馏损失权重
            alpha_dfl: DFL蒸馏损失权重
        """
        super().__init__()
        self.temperature = temperature
        self.alpha_cls = alpha_cls
        self.alpha_box = alpha_box
        self.alpha_dfl = alpha_dfl
    
    def forward(self, student_outputs, teacher_outputs):
        """
        计算响应蒸馏损失
        
        Args:
            student_outputs: 学生模型输出 (cls_logits, box_preds, dfl_preds)
            teacher_outputs: 教师模型输出 (cls_logits, box_preds, dfl_preds)
        
        Returns:
            响应蒸馏损失字典
        """
        s_cls, s_box, s_dfl = student_outputs
        t_cls, t_box, t_dfl = teacher_outputs
        
        losses = {}
        
        # 检查形状是否匹配
        if s_cls.shape != t_cls.shape:
            import warnings
            warnings.warn(f"学生和教师输出形状不匹配: {s_cls.shape} vs {t_cls.shape}, 跳过响应蒸馏")
            # 返回零损失
            losses['cls_distill'] = torch.tensor(0.0, device=s_cls.device)
            losses['box_distill'] = torch.tensor(0.0, device=s_box.device)
            if s_dfl is not None:
                losses['dfl_distill'] = torch.tensor(0.0, device=s_dfl.device)
            return losses
        
        # 分类蒸馏损失 - 使用KL散度
        if self.alpha_cls > 0 and s_cls.numel() > 0:
            # 应用温度缩放
            s_cls_soft = F.log_softmax(s_cls / self.temperature, dim=-1)
            t_cls_soft = F.softmax(t_cls / self.temperature, dim=-1)
            
            cls_loss = F.kl_div(
                s_cls_soft, 
                t_cls_soft, 
                reduction='batchmean'
            ) * (self.temperature ** 2)
            
            losses['cls_distill'] = cls_loss * self.alpha_cls
        
        # 边界框蒸馏损失 - 使用平滑L1损失
        if self.alpha_box > 0 and s_box.shape == t_box.shape and s_box.numel() > 0:
            box_loss = F.smooth_l1_loss(s_box, t_box, reduction='mean')
            losses['box_distill'] = box_loss * self.alpha_box
        
        # DFL蒸馏损失
        if self.alpha_dfl > 0 and s_dfl is not None and t_dfl is not None:
            if s_dfl.shape == t_dfl.shape and s_dfl.numel() > 0:
                # DFL输出的蒸馏
                s_dfl_soft = F.log_softmax(s_dfl / self.temperature, dim=-1)
                t_dfl_soft = F.softmax(t_dfl / self.temperature, dim=-1)
                
                dfl_loss = F.kl_div(
                    s_dfl_soft,
                    t_dfl_soft,
                    reduction='batchmean'
                ) * (self.temperature ** 2)
                
                losses['dfl_distill'] = dfl_loss * self.alpha_dfl
        
        return losses


class RelationDistillationLoss(nn.Module):
    """
    关系蒸馏损失
    蒸馏特征之间的相关性和空间关系
    """
    def __init__(self):
        super().__init__()
    
    def compute_similarity(self, feature):
        """
        计算特征的自相似性矩阵
        
        Args:
            feature: 形状为 [B, C, H, W] 的特征图
        
        Returns:
            相似性矩阵 [B, N, N]，其中 N = H * W
        """
        B, C, H, W = feature.shape
        feature = feature.view(B, C, -1)  # [B, C, N]
        
        # L2归一化
        feature = F.normalize(feature, p=2, dim=1)
        
        # 计算相似性矩阵
        similarity = torch.bmm(feature.transpose(1, 2), feature)  # [B, N, N]
        
        return similarity
    
    def forward(self, student_features, teacher_features):
        """
        计算关系蒸馏损失
        
        Args:
            student_features: 学生模型特征列表
            teacher_features: 教师模型特征列表
        
        Returns:
            关系蒸馏损失
        """
        # 处理特征数量不匹配的情况
        if len(student_features) != len(teacher_features):
            import warnings
            warnings.warn(f"关系蒸馏: 特征数量不匹配: {len(student_features)} vs {len(teacher_features)}, 只使用匹配的特征")
            min_len = min(len(student_features), len(teacher_features))
            student_features = student_features[:min_len]
            teacher_features = teacher_features[:min_len]
        
        if len(student_features) == 0:
            return torch.tensor(0.0, device='cuda' if torch.cuda.is_available() else 'cpu')
        
        loss = 0.0
        num_features = len(student_features)
        
        for s_feat, t_feat in zip(student_features, teacher_features):
            # 调整空间尺寸
            if s_feat.shape[-2:] != t_feat.shape[-2:]:
                s_feat = F.interpolate(
                    s_feat, 
                    size=t_feat.shape[-2:], 
                    mode='bilinear', 
                    align_corners=False
                )
            
            # 计算相似性矩阵
            s_sim = self.compute_similarity(s_feat)
            t_sim = self.compute_similarity(t_feat)
            
            # 计算相似性矩阵之间的损失
            loss += F.mse_loss(s_sim, t_sim)
        
        return loss / num_features


class CombinedDistillationLoss(nn.Module):
    """
    组合蒸馏损失 - Text-Image数据集专用版本
    整合特征蒸馏、响应蒸馏和关系蒸馏
    针对text_image数据集优化，支持更高的损失权重和温度
    """
    def __init__(
        self, 
        student_channels,
        teacher_channels,
        temperature=4.0,  # 针对text_image数据集，默认更高的温度
        alpha_feature=3.0,  # 针对text_image数据集，默认更高的权重
        alpha_response=1.5,
        alpha_relation=1.0,
        use_attention=True,
        text_embedding_weight=0.5  # 文本嵌入蒸馏权重（在trainer中单独处理）
    ):
        """
        Args:
            student_channels: 学生模型特征通道数
            teacher_channels: 教师模型特征通道数
            temperature: 蒸馏温度（text_image模式建议更高）
            alpha_feature: 特征蒸馏损失权重（text_image模式建议更高）
            alpha_response: 响应蒸馏损失权重（text_image模式建议更高）
            alpha_relation: 关系蒸馏损失权重（text_image模式建议更高）
            use_attention: 是否使用注意力机制
            text_embedding_weight: 文本嵌入蒸馏权重（在trainer中单独处理）
        """
        super().__init__()
        
        self.alpha_feature = alpha_feature
        self.alpha_response = alpha_response
        self.alpha_relation = alpha_relation
        self.text_embedding_weight = text_embedding_weight
        
        # 特征蒸馏
        if alpha_feature > 0:
            self.feature_distill = FeatureDistillationLoss(
                student_channels, 
                teacher_channels,
                use_attention=use_attention
            )
        
        # 响应蒸馏
        if alpha_response > 0:
            self.response_distill = ResponseDistillationLoss(
                temperature=temperature
            )
        
        # 关系蒸馏
        if alpha_relation > 0:
            self.relation_distill = RelationDistillationLoss()
    
    def forward(self, student_data, teacher_data):
        """
        计算组合蒸馏损失
        
        Args:
            student_data: 学生模型数据字典，包含 'features' 和 'outputs'
            teacher_data: 教师模型数据字典，包含 'features' 和 'outputs'
        
        Returns:
            损失字典
        """
        losses = {}
        total_distill_loss = 0.0
        
        # 特征蒸馏损失
        if self.alpha_feature > 0:
            feature_loss = self.feature_distill(
                student_data['features'],
                teacher_data['features']
            )
            losses['feature_distill'] = feature_loss * self.alpha_feature
            total_distill_loss += losses['feature_distill']
        
        # 响应蒸馏损失
        if self.alpha_response > 0:
            response_losses = self.response_distill(
                student_data['outputs'],
                teacher_data['outputs']
            )
            for key, value in response_losses.items():
                losses[key] = value
                total_distill_loss += value
        
        # 关系蒸馏损失
        if self.alpha_relation > 0:
            relation_loss = self.relation_distill(
                student_data['features'],
                teacher_data['features']
            )
            losses['relation_distill'] = relation_loss * self.alpha_relation
            total_distill_loss += losses['relation_distill']
        
        losses['total_distill'] = total_distill_loss
        
        return losses

