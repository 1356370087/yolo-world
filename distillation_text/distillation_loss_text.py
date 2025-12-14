"""
知识蒸馏损失函数模块 - 图片-图片文本描述数据集专用版本
实现多种蒸馏损失以保持高精度，专门针对text_image数据集优化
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
    响应蒸馏损失 (分类和回归)
    【核心改进】类别感知蒸馏：只对图片中真实存在的类别计算蒸馏损失
    解决多类别图片中不同类别预测质量不同导致的蒸馏噪声问题
    """
    def __init__(self, temperature=3.0, alpha_cls=1.0, alpha_box=1.0, alpha_dfl=1.0,
                 teacher_conf_thres: float | None = None, class_aware: bool = True):
        super().__init__()
        self.temperature = temperature
        self.alpha_cls = alpha_cls
        self.alpha_box = alpha_box
        self.alpha_dfl = alpha_dfl
        self.teacher_conf_thres = teacher_conf_thres
        self.class_aware = class_aware  # 是否使用类别感知蒸馏

    def forward(self, student_outputs, teacher_outputs, gt_classes=None):
        """
        Args:
            student_outputs: (s_cls, s_box, s_dfl)
            teacher_outputs: (t_cls, t_box, t_dfl)
            gt_classes: List[torch.Tensor] 每个图片的GT类别列表，用于类别感知蒸馏
        """
        s_cls, s_box, s_dfl = student_outputs
        t_cls, t_box, t_dfl = teacher_outputs

        losses = {}

        # 【核心修改三】针对Grounding任务，使用软标签策略而非类别感知过滤
        # 在多物体场景中，如果教师检测到了学生没检测到的"弱小物体"（例如角落里的海胆），
        # 类别感知会把这个信号过滤掉，导致学生永远学不会这个难例。
        # 方案：强制跳过mask逻辑，直接计算KL散度(Soft Targets)
        # 这样教师认为"这里有10%概率是海胆"的信息也能传递给学生
        # 允许学生学习不同物体之间的共现关系（比如贝壳常和海胆在一起）
        
        # 强制关闭类别感知，使用全量软标签蒸馏
        class_mask = None
        
        # 原类别感知逻辑（已完全禁用，保留注释供参考）：
        # if self.class_aware and gt_classes is not None and len(gt_classes) > 0:
        #     # 构建类别mask：只对GT类别计算蒸馏损失
        #     batch_size = s_cls.shape[0] if len(s_cls.shape) > 2 else 1
        #     num_classes = s_cls.shape[-1] if len(s_cls.shape) > 1 else s_cls.shape[0]
        #     
        #     # 创建类别mask [B, num_classes]
        #     class_mask = torch.zeros(batch_size, num_classes, device=s_cls.device, dtype=torch.bool)
        #     for b_idx, gt_cls in enumerate(gt_classes):
        #         if gt_cls is not None and len(gt_cls) > 0:
        #             # gt_cls可能是tensor或list，统一处理
        #             if isinstance(gt_cls, torch.Tensor):
        #                 unique_cls = gt_cls.unique().long()
        #             else:
        #                 unique_cls = torch.tensor(list(set(gt_cls)), device=s_cls.device, dtype=torch.long)
        #             # 确保类别索引在有效范围内
        #             unique_cls = unique_cls[unique_cls >= 0]
        #             unique_cls = unique_cls[unique_cls < num_classes]
        #             if len(unique_cls) > 0:
        #                 class_mask[b_idx, unique_cls] = True
        #     
        #     # 如果所有图片都没有有效类别，回退到全量蒸馏
        #     if class_mask.sum() == 0:
        #         class_mask = None
        # else:
        #     class_mask = None
        # 以上类别感知逻辑已禁用，始终使用全量软标签蒸馏

        # 1. 分类损失 (KL Div) - 全量软标签蒸馏（不使用类别感知）
        if self.alpha_cls > 0 and s_cls.numel() > 0:
            # 全量软标签蒸馏：让学生学习教师输出的完整概率分布
            # 处理学生和教师模型anchor数量不同的情况
            if len(s_cls.shape) == 3 and len(t_cls.shape) == 3:
                # [B, num_anchors, num_classes] 形状
                s_num_anchors = s_cls.shape[1]
                t_num_anchors = t_cls.shape[1]
                s_num_classes = s_cls.shape[2]
                t_num_classes = t_cls.shape[2]
                
                # 首先对齐anchor数量
                if s_num_anchors != t_num_anchors:
                    # 对齐教师输出到学生的anchor数量
                    B, _, _ = t_cls.shape
                    t_cls_reshaped = t_cls.permute(0, 2, 1)  # [B, num_classes, t_num_anchors]
                    t_cls_aligned = F.interpolate(
                        t_cls_reshaped,
                        size=s_num_anchors,
                        mode='linear',
                        align_corners=False
                    ).permute(0, 2, 1)  # [B, s_num_anchors, num_classes]
                else:
                    t_cls_aligned = t_cls
                
                # 然后对齐类别数量（处理类别数不一致的情况）
                # 如果类别数不同，取较小的类别数，截断较大的张量
                if s_num_classes != t_num_classes:
                    min_num_classes = min(s_num_classes, t_num_classes)
                    # 截断到较小的类别数
                    s_cls = s_cls[..., :min_num_classes]
                    t_cls_aligned = t_cls_aligned[..., :min_num_classes]
                
                s_cls_soft = F.log_softmax(s_cls / self.temperature, dim=-1)
                t_cls_soft = F.softmax(t_cls_aligned / self.temperature, dim=-1)
                loss_cls = F.kl_div(s_cls_soft, t_cls_soft, reduction='batchmean') * (self.temperature ** 2)
            else:
                # 其他形状，直接计算
                s_cls_soft = F.log_softmax(s_cls / self.temperature, dim=-1)
                t_cls_soft = F.softmax(t_cls / self.temperature, dim=-1)
                loss_cls = F.kl_div(s_cls_soft, t_cls_soft, reduction='batchmean') * (self.temperature ** 2)
            
            # 可选：根据教师置信度过滤
            if self.teacher_conf_thres is not None and t_cls.numel() > 0:
                with torch.no_grad():
                    t_conf = F.softmax(t_cls, dim=-1).amax(dim=-1)
                    conf_mask = t_conf > self.teacher_conf_thres
                    if conf_mask.sum() > 0:
                        # 只对高置信度预测计算损失
                        loss_cls = loss_cls * (conf_mask.sum().float() / t_conf.numel())
                    else:
                        loss_cls = torch.tensor(0.0, device=s_cls.device)
            
            losses['cls_distill'] = loss_cls * self.alpha_cls

        # 2. BBox 损失 (Smooth L1) - 保持全量，因为box位置信息对所有类别都有用
        if self.alpha_box > 0 and s_box.numel() > 0:
            # 处理学生和教师模型box输出形状不匹配的情况
            if s_box.shape != t_box.shape:
                # 如果形状不匹配，需要对齐
                if len(s_box.shape) == 3:  # [B, num_anchors, 4]
                    s_num_anchors = s_box.shape[1]
                    t_num_anchors = t_box.shape[1]
                    if s_num_anchors != t_num_anchors:
                        # 使用插值对齐教师模型的box输出
                        B, _, box_dim = t_box.shape
                        t_box_reshaped = t_box.view(B, t_num_anchors, box_dim)
                        # 使用1D插值对齐
                        t_box_aligned = F.interpolate(
                            t_box_reshaped.permute(0, 2, 1),  # [B, box_dim, t_num_anchors]
                            size=s_num_anchors,
                            mode='linear',
                            align_corners=False
                        ).permute(0, 2, 1)  # [B, s_num_anchors, box_dim]
                    else:
                        t_box_aligned = t_box
                else:
                    # 2D形状，使用最近邻采样
                    t_box_aligned = F.interpolate(
                        t_box.unsqueeze(0) if len(t_box.shape) == 2 else t_box,
                        size=s_box.shape[-2:],
                        mode='nearest'
                    )
                    if len(t_box.shape) == 2:
                        t_box_aligned = t_box_aligned.squeeze(0)
            else:
                t_box_aligned = t_box
            
            loss_box = F.smooth_l1_loss(s_box, t_box_aligned, reduction='mean')
            losses['box_distill'] = loss_box * self.alpha_box

        # 3. DFL 损失 - 保持全量
        if self.alpha_dfl > 0 and s_dfl is not None and t_dfl is not None:
            # 处理形状不匹配的情况
            if s_dfl.shape != t_dfl.shape:
                if len(s_dfl.shape) == 3:  # [B, num_anchors, dfl_dim]
                    s_num_anchors = s_dfl.shape[1]
                    t_num_anchors = t_dfl.shape[1]
                    if s_num_anchors != t_num_anchors:
                        # 使用插值对齐
                        B, _, dfl_dim = t_dfl.shape
                        t_dfl_reshaped = t_dfl.view(B, t_num_anchors, dfl_dim)
                        t_dfl_aligned = F.interpolate(
                            t_dfl_reshaped.permute(0, 2, 1),  # [B, dfl_dim, t_num_anchors]
                            size=s_num_anchors,
                            mode='linear',
                            align_corners=False
                        ).permute(0, 2, 1)  # [B, s_num_anchors, dfl_dim]
                    else:
                        t_dfl_aligned = t_dfl
                else:
                    t_dfl_aligned = F.interpolate(
                        t_dfl.unsqueeze(0) if len(t_dfl.shape) == 2 else t_dfl,
                        size=s_dfl.shape[-2:],
                        mode='nearest'
                    )
                    if len(t_dfl.shape) == 2:
                        t_dfl_aligned = t_dfl_aligned.squeeze(0)
            else:
                t_dfl_aligned = t_dfl
            
            s_dfl_soft = F.log_softmax(s_dfl / self.temperature, dim=-1)
            t_dfl_soft = F.softmax(t_dfl_aligned / self.temperature, dim=-1)
            loss_dfl = F.kl_div(s_dfl_soft, t_dfl_soft, reduction='batchmean') * (self.temperature ** 2)
            losses['dfl_distill'] = loss_dfl * self.alpha_dfl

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
    组合蒸馏损失 - Text-Image 优化版
    【核心改进】支持类别感知蒸馏，解决多类别图片的蒸馏噪声问题
    """
    def __init__(
        self,
        student_channels,
        teacher_channels,
        temperature=4.0,
        alpha_feature=1.0,   # 降低
        alpha_response=2.0,  # 提高
        alpha_attention=1.0, # 新增
        alpha_relation=0.0,  # 可选，这里用 Attention 替代了 Relation
        teacher_conf_thres: float | None = None,
        class_aware: bool = True,  # 是否使用类别感知蒸馏
        use_attention=True,
        text_embedding_weight=0.5  # 文本嵌入蒸馏权重（在trainer中单独处理）
    ):
        super().__init__()

        self.alpha_feature = alpha_feature
        self.alpha_response = alpha_response
        self.alpha_attention = alpha_attention
        self.alpha_relation = alpha_relation
        self.class_aware = class_aware
        self.text_embedding_weight = text_embedding_weight

        if alpha_feature > 0:
            self.feature_distill = FeatureDistillationLoss(student_channels, teacher_channels, use_attention=use_attention)

        if alpha_response > 0:
            self.response_distill = ResponseDistillationLoss(
                temperature=temperature,
                teacher_conf_thres=teacher_conf_thres,
                class_aware=class_aware
            )

        # 【新增】注意力蒸馏
        if alpha_attention > 0:
            self.attention_distill = AttentionDistillationLoss()
        
        # 关系蒸馏（可选）
        if alpha_relation > 0:
            self.relation_distill = RelationDistillationLoss()

    def forward(self, student_data, teacher_data, gt_classes=None):
        """
        Args:
            student_data: {'features': List[Tensor], 'outputs': (cls, box, dfl)}
            teacher_data: {'features': List[Tensor], 'outputs': (cls, box, dfl)}
            gt_classes: List[torch.Tensor] 每个图片的GT类别列表，用于类别感知蒸馏
        """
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

        # 3. 响应蒸馏 (输出头) - 【核心改进】传递GT类别信息
        if self.alpha_response > 0:
            l_resp = self.response_distill(student_data['outputs'], teacher_data['outputs'], gt_classes=gt_classes)
            for k, v in l_resp.items():
                losses[k] = v
                total_distill_loss += v

        # 4. 关系蒸馏（可选）
        if self.alpha_relation > 0:
            l_rel = self.relation_distill(student_data['features'], teacher_data['features'])
            losses['relation_distill'] = l_rel * self.alpha_relation
            total_distill_loss += losses['relation_distill']

        losses['total_distill'] = total_distill_loss
        return losses

