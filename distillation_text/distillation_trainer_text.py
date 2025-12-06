"""
知识蒸馏训练器 - 图片-图片文本描述数据集专用版本
基于YOLO-World模型的高精度知识蒸馏训练，专门针对text_image数据集优化

特性：
    - 特征层蒸馏：传递中间层的表示能力
    - 响应蒸馏：蒸馏分类和回归输出
    - 关系蒸馏：保持特征间的空间关系
    - 文本嵌入蒸馏：专门针对text_image数据集的文本特征蒸馏
    - 自适应权重调整：根据训练阶段动态调整损失权重
"""

import warnings
warnings.filterwarnings('ignore')

import time
from pathlib import Path
from typing import Any
import torch
import torch.nn as nn
from copy import deepcopy
import matplotlib.pyplot as plt
import numpy as np
import yaml
import json

from ultralytics.models.yolo.world.train_world import WorldTrainerFromScratch
from ultralytics.nn.tasks import WorldModel, load_checkpoint
from ultralytics.utils import DEFAULT_CFG, LOGGER, RANK, colorstr
from ultralytics.utils.torch_utils import unwrap_model, autocast
from .distillation_loss_text import CombinedDistillationLoss


class DistillationTrainerText(WorldTrainerFromScratch):
    """
    知识蒸馏训练器 - Text-Image数据集专用版本

    继承自 WorldTrainerFromScratch，专门针对图片-图片文本描述数据集进行优化。
    支持 data 参数为字典配置 (Text-Image/Grounding模式)。

    改进点：
        1. 添加文本嵌入蒸馏损失，专门处理文本特征
        2. 优化损失权重调度，针对text_image数据集调整
        3. 改进特征提取，更好地处理文本引导的特征
        4. 自适应权重调整，根据训练进度动态调整
    """

    def __init__(self, cfg=DEFAULT_CFG, overrides: dict[str, Any] | None = None, _callbacks=None):
        """
        初始化知识蒸馏训练器

        Args:
            cfg: 配置字典
            overrides: 配置覆盖项，必须包含 'teacher_model' 参数
            _callbacks: 回调函数列表
        """
        if overrides is None:
            overrides = {}

        # 检查必需参数
        if 'teacher_model' not in overrides:
            raise ValueError("必须指定教师模型路径 'teacher_model'")

        self.teacher_model_path = overrides.pop('teacher_model')

        # 蒸馏超参数（针对text_image数据集优化）
        self.distill_temperature = overrides.pop('distill_temperature', 4.0)  # 更高的温度
        self.alpha_feature = overrides.pop('alpha_feature', 3.0)  # 更高的特征蒸馏权重
        self.alpha_response = overrides.pop('alpha_response', 1.5)  # 更高的响应蒸馏权重
        self.alpha_relation = overrides.pop('alpha_relation', 1.0)  # 更高的关系蒸馏权重
        self.alpha_hard = overrides.pop('alpha_hard', 0.7)  # 更高的硬标签权重
        self.use_attention = overrides.pop('use_attention', True)

        # 是否使用渐进式蒸馏（随训练进行调整权重）
        self.progressive_distill = overrides.pop('progressive_distill', True)
        
        # Text-Image专用参数
        self.text_embedding_weight = overrides.pop('text_embedding_weight', 0.5)
        self.adaptive_weight_schedule = overrides.pop('adaptive_weight_schedule', True)

        super().__init__(cfg, overrides, _callbacks)

        self.teacher_model = None
        self.distill_criterion = None

        # 初始化损失历史记录
        self.loss_history = {
            'epoch': [],
            'train_loss': [],  # 总训练损失
            'train_box_loss': [],  # box损失
            'train_cls_loss': [],  # 分类损失
            'train_dfl_loss': [],  # DFL损失
            'train_distill_loss': [],  # 蒸馏损失
            'train_text_embedding_loss': [],  # 文本嵌入蒸馏损失
            'val_loss': [],  # 验证总损失
            'val_box_loss': [],
            'val_cls_loss': [],
            'val_dfl_loss': [],
            'smooth_train_loss': [],  # 平滑训练损失（移动平均）
            'smooth_val_loss': [],  # 平滑验证损失
        }
        self.smooth_window = 5  # 平滑窗口大小

    def _setup_train(self):
        """设置训练，包括加载教师模型和初始化蒸馏损失"""
        super()._setup_train()

        # 加载教师模型
        self._load_teacher_model()

        # 初始化蒸馏损失
        self._init_distill_criterion()

    def _load_teacher_model(self):
        """加载并冻结教师模型"""
        LOGGER.info(f"{colorstr('教师模型:')} 正在加载 {self.teacher_model_path}...")

        # 加载教师模型
        teacher_ckpt = torch.load(self.teacher_model_path, map_location='cpu')

        # 尝试多种方式获取模型权重
        teacher_state_dict = None
        teacher_cfg_from_ckpt = None

        if 'ema' in teacher_ckpt and teacher_ckpt['ema'] is not None:
            # 使用EMA模型作为教师（推荐）
            LOGGER.info("使用EMA模型权重")
            if hasattr(teacher_ckpt['ema'], 'state_dict'):
                teacher_state_dict = teacher_ckpt['ema'].float().state_dict()
                # 尝试获取yaml配置
                if hasattr(teacher_ckpt['ema'], 'yaml'):
                    teacher_cfg_from_ckpt = teacher_ckpt['ema'].yaml
            else:
                teacher_state_dict = teacher_ckpt['ema']
        elif 'model' in teacher_ckpt and teacher_ckpt['model'] is not None:
            # 使用普通模型权重
            LOGGER.info("使用普通模型权重")
            if hasattr(teacher_ckpt['model'], 'state_dict'):
                teacher_state_dict = teacher_ckpt['model'].float().state_dict()
                if hasattr(teacher_ckpt['model'], 'yaml'):
                    teacher_cfg_from_ckpt = teacher_ckpt['model'].yaml
            else:
                teacher_state_dict = teacher_ckpt['model']
        else:
            # 直接使用checkpoint（可能是纯权重文件）
            LOGGER.info("使用checkpoint作为权重字典")
            teacher_state_dict = teacher_ckpt

        # 尝试从checkpoint中获取yaml配置
        if teacher_cfg_from_ckpt is None and 'model' in teacher_ckpt:
            if hasattr(teacher_ckpt.get('model'), 'yaml'):
                teacher_cfg_from_ckpt = teacher_ckpt['model'].yaml

        # 创建教师模型实例
        # 优先使用checkpoint中的yaml配置，否则自动推断
        if teacher_cfg_from_ckpt:
            teacher_cfg = teacher_cfg_from_ckpt
            LOGGER.info("使用checkpoint中的模型配置")
        elif str(self.teacher_model_path).endswith('.yaml'):
            teacher_cfg = self.teacher_model_path
            LOGGER.info(f"使用YAML配置文件: {teacher_cfg}")
        else:
            # 自动推断教师模型的配置
            teacher_cfg = self._infer_model_cfg(self.teacher_model_path)
            LOGGER.info(f"自动推断教师模型配置: {teacher_cfg}")

        self.teacher_model = WorldModel(
            teacher_cfg,
            ch=self.data["channels"],
            nc=min(self.data["nc"], 80),
            verbose=RANK == -1
        )

        # 加载权重
        self.teacher_model.load_state_dict(teacher_state_dict, strict=False)

        # 移动到设备并设置为评估模式
        self.teacher_model = self.teacher_model.to(self.device)
        self.teacher_model.eval()

        # 冻结教师模型参数
        for param in self.teacher_model.parameters():
            param.requires_grad = False

        LOGGER.info(f"{colorstr('教师模型:')} 加载成功，参数已冻结")

    def _init_distill_criterion(self):
        """初始化蒸馏损失函数"""
        # 获取学生和教师模型的特征通道数
        student_model = unwrap_model(self.model)
        teacher_model = unwrap_model(self.teacher_model)

        # 从backbone中提取特征层的通道数 [P3, P4, P5]
        student_channels = self._get_feature_channels(student_model)
        teacher_channels = self._get_feature_channels(teacher_model)

        LOGGER.info(f"{colorstr('蒸馏配置:')} 学生通道={student_channels}, 教师通道={teacher_channels}")

        # 创建组合蒸馏损失
        self.distill_criterion = CombinedDistillationLoss(
            student_channels=student_channels,
            teacher_channels=teacher_channels,
            temperature=self.distill_temperature,
            alpha_feature=self.alpha_feature,
            alpha_response=self.alpha_response,
            alpha_relation=self.alpha_relation,
            use_attention=self.use_attention,
            text_embedding_weight=self.text_embedding_weight  # 添加文本嵌入权重
        ).to(self.device)

        LOGGER.info(
            f"{colorstr('蒸馏损失:')} temperature={self.distill_temperature}, "
            f"α_feature={self.alpha_feature}, α_response={self.alpha_response}, "
            f"α_relation={self.alpha_relation}, α_hard={self.alpha_hard}, "
            f"α_text_embedding={self.text_embedding_weight}"
        )

    def _infer_model_cfg(self, model_path):
        """从模型文件名推断模型配置"""
        model_name = str(model_path).lower()
        model_configs = {
            'yolov8s-world': 'yolov8s-worldv2.yaml',
            'yolov8m-world': 'yolov8m-worldv2.yaml',
            'yolov8l-world': 'yolov8l-worldv2.yaml',
            'yolov8x-world': 'yolov8x-worldv2.yaml',
        }
        for model_key, config_name in model_configs.items():
            if model_key in model_name:
                LOGGER.info(f"检测到模型类型: {model_key}")
                return config_name
        LOGGER.warning(f"无法从文件名推断模型类型，使用默认配置: yolov8x-worldv2.yaml")
        return 'yolov8x-worldv2.yaml'

    def _get_feature_channels(self, model):
        """获取模型特征层的通道数"""
        # YOLOv8 特征层索引通常为 [15, 18, 21]
        feature_indices = [15, 18, 21]
        channels = []

        for idx in feature_indices:
            if idx < len(model.model):
                layer = model.model[idx]
                try:
                    # 尝试获取 C2f 或 Conv 层的输出通道
                    if hasattr(layer, 'cv2'):
                        if hasattr(layer.cv2, 'conv'):
                            channels.append(layer.cv2.conv.out_channels)
                        else:
                            channels.append(layer.cv2.out_channels)
                    elif hasattr(layer, 'conv'):
                        channels.append(layer.conv.out_channels)
                    elif hasattr(layer, 'out_channels'):
                        channels.append(layer.out_channels)
                except:
                    pass

        if len(channels) != 3:
            LOGGER.warning(f"特征通道获取不完整，使用Fallback配置")
            # 简单的 Fallback 逻辑，假设是 L/X 模型
            channels = [256, 512, 1024]

        return channels

    def _extract_features(self, model, x, txt_feats=None):
        """
        从模型中提取中间层特征
        专门针对text_image数据集优化，确保正确处理文本特征
        """
        features = []
        feature_indices = [15, 18, 21]  # P3, P4, P5对应的层索引

        # 保存原始txt_feats用于WorldDetect (因为中间层可能会修改它)
        ori_txt_feats = txt_feats.clone() if txt_feats is not None else None

        y = []
        for i, m in enumerate(model.model):
            if m.f != -1:  # if not from previous layer
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]

            # 检查是否需要特殊参数的层 (YOLO-World 特有)
            if hasattr(m, '__class__'):
                class_name = m.__class__.__name__

                if 'C2fAttn' in class_name:
                    # C2fAttn需要文本特征引导 attention
                    if txt_feats is not None:
                        x = m(x, txt_feats)
                    else:
                        # 对于text_image数据集，txt_feats应该总是存在
                        batch_size = x.shape[0] if isinstance(x, torch.Tensor) else x[0].shape[0]
                        nc = getattr(model, 'nc', 80)
                        embed_dim = 512  # CLIP embedding dimension
                        guide = torch.zeros(batch_size, nc, embed_dim, device=x.device, dtype=x.dtype)
                        x = m(x, guide)

                elif 'WorldDetect' in class_name:
                    # WorldDetect需要text参数
                    if ori_txt_feats is not None:
                        x = m(x, ori_txt_feats)
                    else:
                        # 对于text_image数据集，ori_txt_feats应该总是存在
                        batch_size = x[0].shape[0] if isinstance(x, list) else x.shape[0]
                        nc = getattr(model, 'nc', 80)
                        embed_dim = 512
                        text = torch.zeros(batch_size, nc, embed_dim, device=x[0].device if isinstance(x, list) else x.device, dtype=x[0].dtype if isinstance(x, list) else x.dtype)
                        x = m(x, text)

                elif 'ImagePoolingAttn' in class_name:
                    # ImagePoolingAttn会更新txt_feats
                    if txt_feats is not None:
                        txt_feats = m(x, txt_feats)
                    else:
                        x = m(x)

                else:
                    x = m(x)
            else:
                x = m(x)

            y.append(x if m.i in model.save else None)

            # 保存需要的特征层 P3, P4, P5
            if m.i in feature_indices:
                features.append(x)

        return features, x, ori_txt_feats  # 返回文本特征用于蒸馏

    def _compute_text_embedding_loss(self, student_txt_feats, teacher_txt_feats):
        """
        计算文本嵌入蒸馏损失
        专门针对text_image数据集，蒸馏文本特征表示
        """
        if student_txt_feats is None or teacher_txt_feats is None:
            return torch.tensor(0.0, device=self.device)
        
        # 确保形状匹配
        if student_txt_feats.shape != teacher_txt_feats.shape:
            # 尝试调整形状
            if student_txt_feats.shape[0] == teacher_txt_feats.shape[0]:
                # 如果batch size相同，只调整其他维度
                min_shape = tuple(min(s, t) for s, t in zip(student_txt_feats.shape[1:], teacher_txt_feats.shape[1:]))
                student_txt_feats = student_txt_feats[:, :min_shape[0], :min_shape[1]]
                teacher_txt_feats = teacher_txt_feats[:, :min_shape[0], :min_shape[1]]
            else:
                return torch.tensor(0.0, device=self.device)
        
        # 使用余弦相似度损失
        student_norm = torch.nn.functional.normalize(student_txt_feats, p=2, dim=-1)
        teacher_norm = torch.nn.functional.normalize(teacher_txt_feats, p=2, dim=-1)
        
        # 计算MSE损失
        text_loss = torch.nn.functional.mse_loss(student_norm, teacher_norm)
        
        return text_loss

    def _do_train(self):
        """执行训练循环，重写以支持蒸馏"""
        if self.world_size > 1:
            self._setup_ddp()
        self._setup_train()

        nb = len(self.train_loader)
        nw = max(round(self.args.warmup_epochs * nb), 100) if self.args.warmup_epochs > 0 else -1
        last_opt_step = -1
        self.epoch_time = None
        self.epoch_time_start = time.time()
        self.train_time_start = time.time()
        self.run_callbacks("on_train_start")

        LOGGER.info(
            f"图像尺寸 {self.args.imgsz} train, {self.args.imgsz} val\n"
            f"使用 {self.train_loader.num_workers * (self.world_size or 1)} dataloader workers\n"
            f"结果保存到 {colorstr('bold', self.save_dir)}\n"
            f"开始训练 " + (f"{self.args.time} 小时..." if self.args.time else f"{self.epochs} epochs...")
        )

        if self.args.close_mosaic:
            base_idx = (self.epochs - self.args.close_mosaic) * nb
            self.plot_idx.extend([base_idx, base_idx + 1, base_idx + 2])

        epoch = self.start_epoch
        self.optimizer.zero_grad()

        from ultralytics.utils import TQDM

        while True:
            self.epoch = epoch
            self.run_callbacks("on_train_epoch_start")

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.scheduler.step()

            self._model_train()
            if RANK != -1:
                self.train_loader.sampler.set_epoch(epoch)

            pbar = enumerate(self.train_loader)

            if epoch == (self.epochs - self.args.close_mosaic):
                self._close_dataloader_mosaic()
                self.train_loader.reset()

            if RANK in {-1, 0}:
                LOGGER.info(self.progress_string())
                pbar = TQDM(enumerate(self.train_loader), total=nb)

            self.tloss = None

            for i, batch in pbar:
                self.run_callbacks("on_train_batch_start")
                ni = i + nb * epoch

                # Warmup
                if ni <= nw:
                    xi = [0, nw]
                    self.accumulate = max(1, int(torch.tensor([1, self.args.nbs / self.batch_size]).round()[1]))
                    for j, x in enumerate(self.optimizer.param_groups):
                        x["lr"] = torch.tensor(
                            [self.args.warmup_bias_lr if j == 0 else 0.0, x["initial_lr"] * self.lf(epoch)]
                        )[1]
                        if "momentum" in x:
                            x["momentum"] = torch.tensor([self.args.warmup_momentum, self.args.momentum])[1]

                # 前向传播
                with autocast(self.amp):
                    batch = self.preprocess_batch(batch)

                    # 获取文本特征（text_image数据集必须存在）
                    txt_feats = batch.get("txt_feats", None)
                    if txt_feats is None:
                        LOGGER.warning("警告: text_image数据集模式下未找到txt_feats，使用dummy特征")

                    # 学生模型前向传播（带特征提取）
                    student_model = unwrap_model(self.model)
                    student_features, student_preds, student_txt_feats = self._extract_features(
                        student_model,
                        batch["img"],
                        txt_feats
                    )

                    # 计算原始损失（硬标签）
                    if self.args.compile:
                        hard_loss, hard_loss_items = student_model.loss(batch, student_preds)
                    else:
                        hard_loss, hard_loss_items = self.model(batch)

                    hard_loss = hard_loss.sum() * self.alpha_hard

                    # 教师模型前向传播（无梯度）
                    with torch.no_grad():
                        teacher_features, teacher_preds, teacher_txt_feats = self._extract_features(
                            self.teacher_model,
                            batch["img"],
                            txt_feats
                        )

                    # 准备蒸馏数据
                    student_data = {
                        'features': student_features,
                        'outputs': self._parse_model_outputs(student_preds)
                    }

                    teacher_data = {
                        'features': teacher_features,
                        'outputs': self._parse_model_outputs(teacher_preds)
                    }

                    # 计算蒸馏损失
                    distill_losses = self.distill_criterion(student_data, teacher_data)

                    # 计算文本嵌入蒸馏损失
                    text_embedding_loss = self._compute_text_embedding_loss(
                        student_txt_feats, teacher_txt_feats
                    ) * self.text_embedding_weight
                    distill_losses['text_embedding_distill'] = text_embedding_loss

                    # 自适应权重调度（针对text_image数据集优化）
                    if self.adaptive_weight_schedule:
                        progress = epoch / self.epochs
                        # 早期阶段更注重硬标签，后期更注重蒸馏
                        hard_weight = 1.0 - 0.2 * progress
                        distill_weight = 0.8 + 0.2 * progress
                    else:
                        hard_weight = 1.0
                        distill_weight = 1.0

                    # 渐进式蒸馏
                    if self.progressive_distill:
                        progress = epoch / self.epochs
                        distill_weight *= (1.0 - 0.2 * progress)  # 更温和的衰减
                    else:
                        distill_weight = 1.0

                    total_distill_loss = distill_losses['total_distill'] * distill_weight + text_embedding_loss

                    # 总损失
                    self.loss = hard_loss * hard_weight + total_distill_loss

                    if RANK != -1:
                        self.loss *= self.world_size

                    self.loss_items = torch.cat([
                        hard_loss_items,
                        torch.tensor([total_distill_loss.item()], device=self.device)
                    ])

                    self.tloss = self.loss_items if self.tloss is None else (self.tloss * i + self.loss_items) / (i + 1)

                self.scaler.scale(self.loss).backward()

                if ni - last_opt_step >= self.accumulate:
                    self.optimizer_step()
                    last_opt_step = ni

                    if self.args.time:
                        self.stop = (time.time() - self.train_time_start) > (self.args.time * 3600)
                        if RANK != -1:
                            broadcast_list = [self.stop if RANK == 0 else None]
                            torch.distributed.broadcast_object_list(broadcast_list, 0)
                            self.stop = broadcast_list[0]
                        if self.stop:
                            break

                if RANK in {-1, 0}:
                    self.run_callbacks("on_batch_end")
                    if self.args.plots and ni in self.plot_idx:
                        self.plot_training_samples(batch, ni)

                self.run_callbacks("on_train_batch_end")

            self.lr = {f"lr/pg{ir}": x["lr"] for ir, x in enumerate(self.optimizer.param_groups)}

            self.run_callbacks("on_train_epoch_end")
            if RANK in {-1, 0}:
                final_epoch = epoch + 1 >= self.epochs
                self.ema.update_attr(self.model, include=["yaml", "nc", "args", "names", "stride", "class_weights"])

                if self.args.val or final_epoch or self.stopper.possible_stop or self.stop:
                    self._clear_memory(threshold=0.5)
                    self.metrics, self.fitness = self.validate()

            if self._handle_nan_recovery(epoch):
                continue

            self.nan_recovery_attempts = 0
            if RANK in {-1, 0}:
                self._record_epoch_losses(epoch)
                if epoch > 0:
                    self._plot_loss_curves()

                self.save_metrics(metrics={**self.label_loss_items(self.tloss), **self.metrics, **self.lr})
                self.stop |= self.stopper(epoch + 1, self.fitness) or final_epoch
                if self.args.time:
                    self.stop |= (time.time() - self.train_time_start) > (self.args.time * 3600)

                if self.args.save or final_epoch:
                    self.save_model()
                    self.run_callbacks("on_model_save")

            t = time.time()
            self.epoch_time = t - self.epoch_time_start
            self.epoch_time_start = t

            self.run_callbacks("on_fit_epoch_end")
            self._clear_memory(0.5)

            if self.stop:
                break

            epoch += 1

        if RANK in {-1, 0}:
            seconds = time.time() - self.train_time_start
            LOGGER.info(f"\n{epoch - self.start_epoch + 1} epochs 完成，耗时 {seconds / 3600:.3f} 小时.")
            self.final_eval()
            if self.args.plots:
                self.plot_metrics()
            self.run_callbacks("on_train_end")

        self._clear_memory()
        from ultralytics.utils.torch_utils import unset_deterministic
        unset_deterministic()
        self.run_callbacks("teardown")

    def _parse_model_outputs(self, outputs):
        """
        解析模型输出为蒸馏所需的格式
        兼容 YOLOv8 和 YOLO-World 输出结构
        """
        if isinstance(outputs, (list, tuple)):
            nc = self.data.get('nc', 80)
            reg_max = 16

            cls_logits_list = []
            box_preds_list = []
            dfl_preds_list = []

            for out in outputs:
                if isinstance(out, (list, tuple)):
                    out = out[0] if len(out) > 0 else out

                if not isinstance(out, torch.Tensor):
                    continue

                # 标准化形状 [B, no, H, W] -> [B, H*W, no]
                if len(out.shape) == 4:
                    B, no, H, W = out.shape
                    out = out.view(B, no, -1).permute(0, 2, 1)
                elif len(out.shape) == 3:
                    if out.shape[2] != (reg_max * 4 + nc):
                        out = out.permute(0, 2, 1)

                last_dim = out.shape[-1]

                # 依据维度切分 Box, Cls, DFL
                if last_dim == reg_max * 4 + nc:
                    dfl = out[..., :reg_max*4]
                    cls = out[..., reg_max*4:]
                    box = torch.zeros(out.shape[0], out.shape[1], 4, device=out.device, dtype=out.dtype)
                elif last_dim == 4 + nc:
                    box = out[..., :4]
                    cls = out[..., 4:]
                    dfl = torch.zeros(out.shape[0], out.shape[1], reg_max*4, device=out.device, dtype=out.dtype)
                else:
                    continue

                cls_logits_list.append(cls)
                box_preds_list.append(box)
                dfl_preds_list.append(dfl)

            if not cls_logits_list:
                B = outputs[0].shape[0] if len(outputs) > 0 else 1
                return (
                    torch.zeros(B, 0, nc, device=self.device),
                    torch.zeros(B, 0, 4, device=self.device),
                    torch.zeros(B, 0, reg_max*4, device=self.device)
                )

            cls_logits = torch.cat(cls_logits_list, dim=1)
            box_preds = torch.cat(box_preds_list, dim=1)
            dfl_preds = torch.cat(dfl_preds_list, dim=1)

            return (cls_logits, box_preds, dfl_preds)
        else:
            # 单一 Tensor 输出的情况
            nc = self.data.get('nc', 80)
            cls_logits = outputs[..., 4:4+nc]
            box_preds = outputs[..., :4]
            dfl_preds = outputs[..., 4+nc:] if outputs.shape[-1] > 4+nc else None
            return (cls_logits, box_preds, dfl_preds)

    def validate(self):
        """重写验证方法，临时移除 distill loss 以防止 shape 不匹配"""
        original_loss_items = None
        original_tloss = None

        if hasattr(self, 'loss_items') and self.loss_items is not None:
            if len(self.loss_items) > len(self.loss_names):
                original_loss_items = self.loss_items.clone()
                self.loss_items = self.loss_items[:len(self.loss_names)]

        if hasattr(self, 'tloss') and self.tloss is not None:
            if len(self.tloss) > len(self.loss_names):
                original_tloss = self.tloss.clone()
                self.tloss = self.tloss[:len(self.loss_names)]

        try:
            metrics, fitness = super().validate()
        finally:
            if original_loss_items is not None:
                self.loss_items = original_loss_items
            if original_tloss is not None:
                self.tloss = original_tloss

        return metrics, fitness

    def label_loss_items(self, loss_items: list[float] | None = None, prefix: str = "train"):
        keys = [f"{prefix}/{x}" for x in self.loss_names]
        if prefix == "train" and loss_items is not None and len(loss_items) > len(self.loss_names):
            keys.append(f"{prefix}/distill_loss")

        if loss_items is not None:
            if len(loss_items) > len(keys):
                loss_items = loss_items[:len(keys)]
            elif len(loss_items) < len(keys):
                loss_items = list(loss_items) + [0.0] * (len(keys) - len(loss_items))
            loss_items = [round(float(x), 5) for x in loss_items]
            return dict(zip(keys, loss_items))
        else:
            return keys

    def _record_epoch_losses(self, epoch):
        """记录损失到历史字典"""
        self.loss_history['epoch'].append(epoch)
        if hasattr(self, 'tloss') and self.tloss is not None:
            tloss = self.tloss.cpu().numpy() if isinstance(self.tloss, torch.Tensor) else self.tloss
            if len(tloss) >= 3:
                self.loss_history['train_box_loss'].append(float(tloss[0]))
                self.loss_history['train_cls_loss'].append(float(tloss[1]))
                self.loss_history['train_dfl_loss'].append(float(tloss[2]))
                self.loss_history['train_loss'].append(float(tloss[0] + tloss[1] + tloss[2]))
                if len(tloss) >= 4:
                    self.loss_history['train_distill_loss'].append(float(tloss[3]))
                else:
                    self.loss_history['train_distill_loss'].append(0.0)
            else:
                self.loss_history['train_loss'].append(0.0)
                self.loss_history['train_distill_loss'].append(0.0)

        if hasattr(self, 'metrics') and self.metrics is not None:
            val_box = self.metrics.get('val/box_loss', 0.0)
            val_cls = self.metrics.get('val/cls_loss', 0.0)
            val_dfl = self.metrics.get('val/dfl_loss', 0.0)
            self.loss_history['val_box_loss'].append(float(val_box))
            self.loss_history['val_cls_loss'].append(float(val_cls))
            self.loss_history['val_dfl_loss'].append(float(val_dfl))
            self.loss_history['val_loss'].append(float(val_box + val_cls + val_dfl))

        # 计算平滑损失
        if len(self.loss_history['train_loss']) >= self.smooth_window:
            smooth_train = np.mean(self.loss_history['train_loss'][-self.smooth_window:])
            self.loss_history['smooth_train_loss'].append(float(smooth_train))
        else:
            self.loss_history['smooth_train_loss'].append(0.0)

        if len(self.loss_history['val_loss']) >= self.smooth_window:
            smooth_val = np.mean(self.loss_history['val_loss'][-self.smooth_window:])
            self.loss_history['smooth_val_loss'].append(float(smooth_val))
        else:
            self.loss_history['smooth_val_loss'].append(0.0)

        LOGGER.info(
            f"Epoch {epoch} | "
            f"Train Distill: {self.loss_history['train_distill_loss'][-1]:.4f} | "
            f"Smooth T/V: {self.loss_history['smooth_train_loss'][-1]:.4f}/"
            f"{self.loss_history['smooth_val_loss'][-1]:.4f}"
        )

    def _plot_loss_curves(self):
        """绘制损失曲线"""
        try:
            plt.switch_backend('Agg')
            epochs = self.loss_history['epoch']
            if len(epochs) == 0:
                return

            save_dir = Path(self.save_dir) / 'loss_curves'
            save_dir.mkdir(parents=True, exist_ok=True)

            fig, axes = plt.subplots(2, 2, figsize=(16, 12))

            # Plot 1: Total Loss
            ax1 = axes[0, 0]
            ax1.plot(epochs, self.loss_history['train_loss'], label='Train')
            ax1.plot(epochs, self.loss_history['val_loss'], label='Val')
            ax1.set_title('Total Loss')
            ax1.legend()

            # Plot 2: Distill Loss
            ax2 = axes[0, 1]
            ax2.plot(epochs, self.loss_history['train_distill_loss'], 'm-', label='Distill')
            ax2.set_title('Distillation Loss')
            ax2.legend()

            # Plot 3: Components
            ax3 = axes[1, 0]
            ax3.plot(epochs, self.loss_history['train_box_loss'], label='Box')
            ax3.plot(epochs, self.loss_history['train_cls_loss'], label='Cls')
            ax3.plot(epochs, self.loss_history['train_dfl_loss'], label='DFL')
            ax3.set_title('Loss Components')
            ax3.legend()

            # Plot 4: Smooth
            ax4 = axes[1, 1]
            ax4.plot(epochs, self.loss_history['smooth_train_loss'], label='Smooth Train')
            ax4.plot(epochs, self.loss_history['smooth_val_loss'], label='Smooth Val')
            ax4.set_title('Smoothed Loss')
            ax4.legend()

            plt.tight_layout()
            plt.savefig(save_dir / 'loss_curves_realtime.png')
            plt.close(fig)

        except Exception as e:
            LOGGER.warning(f"绘制损失曲线时出错: {e}")
