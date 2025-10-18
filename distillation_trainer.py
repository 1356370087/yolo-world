"""
知识蒸馏训练器
基于YOLO-World模型的高精度知识蒸馏训练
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

from ultralytics.models.yolo.world.train import WorldTrainer
from ultralytics.nn.tasks import WorldModel, load_checkpoint
from ultralytics.utils import DEFAULT_CFG, LOGGER, RANK, colorstr
from ultralytics.utils.torch_utils import unwrap_model, autocast
from distillation_loss import CombinedDistillationLoss


class DistillationTrainer(WorldTrainer):
    """
    知识蒸馏训练器
    
    继承自WorldTrainer，实现教师-学生模型的知识蒸馏训练
    通过多种蒸馏策略保持学生模型的高精度
    
    特性：
        - 特征层蒸馏：传递中间层的表示能力
        - 响应蒸馏：蒸馏分类和回归输出
        - 关系蒸馏：保持特征间的空间关系
        - 自适应权重调整：根据训练阶段动态调整损失权重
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
        
        # 蒸馏超参数
        self.distill_temperature = overrides.pop('distill_temperature', 3.0)
        self.alpha_feature = overrides.pop('alpha_feature', 2.0)
        self.alpha_response = overrides.pop('alpha_response', 1.0)
        self.alpha_relation = overrides.pop('alpha_relation', 0.5)
        self.alpha_hard = overrides.pop('alpha_hard', 0.5)  # 原始损失权重
        self.use_attention = overrides.pop('use_attention', True)
        
        # 是否使用渐进式蒸馏（随训练进行调整权重）
        self.progressive_distill = overrides.pop('progressive_distill', True)
        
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
        
        # 尝试从charckpoint中获取yaml配置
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
            # 自动推断教师模型的配置（从charckpoint文件名推断）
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
        # 通常对应于模型的第4、6、9层输出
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
            use_attention=self.use_attention
        ).to(self.device)
        
        LOGGER.info(
            f"{colorstr('蒸馏损失:')} temperature={self.distill_temperature}, "
            f"α_feature={self.alpha_feature}, α_response={self.alpha_response}, "
            f"α_relation={self.alpha_relation}, α_hard={self.alpha_hard}"
        )
    
    def _infer_model_cfg(self, model_path):
        """
        从模型文件名推断模型配置
        
        Args:
            model_path: 模型文件路径
            
        Returns:
            模型配置路径或名称
        """
        model_name = str(model_path).lower()
        
        # 支持的YOLO-World模型配置映射
        model_configs = {
            'yolov8s-world': 'yolov8s-world',
            'yolov8s-worldv2': 'yolov8s-worldv2',
            'yolov8m-world': 'yolov8m-world',
            'yolov8m-worldv2': 'yolov8m-worldv2',
            'yolov8l-world': 'yolov8l-world',
            'yolov8l-worldv2': 'yolov8l-worldv2',
            'yolov8x-world': 'yolov8x-world',
            'yolov8x-worldv2': 'yolov8x-worldv2',
        }
        
        # 尝试从文件名匹配模型类型
        for model_key, config_name in model_configs.items():
            if model_key in model_name:
                LOGGER.info(f"检测到模型类型: {model_key}")
                return config_name
        
        # 默认使用yolov8x-worldv2配置（通常作为教师模型）
        LOGGER.warning(f"无法从文件名推断模型类型，使用默认配置: yolov8x-worldv2")
        return 'yolov8x-worldv2'
    
    def _get_feature_channels(self, model):
        """
        获取模型特征层的通道数
        
        Args:
            model: YOLO模型
        
        Returns:
            特征通道数列表 [P3, P4, P5]
        """
        # 对于YOLOv8-World模型，检测头输入来自第15、18、21层
        # 这些层对应P3、P4、P5特征
        feature_indices = [15, 18, 21]  # 默认YOLOv8架构
        
        channels = []
        for idx in feature_indices:
            if idx < len(model.model):
                layer = model.model[idx]
                # C2fAttn层，检查其输出通道
                if hasattr(layer, 'cv2'):
                    # C2fAttn的cv2是最后的输出层
                    if hasattr(layer.cv2, 'conv'):
                        channels.append(layer.cv2.conv.out_channels)
                    else:
                        # 如果cv2是Conv对象
                        channels.append(layer.cv2.out_channels if hasattr(layer.cv2, 'out_channels') else 64)
                elif hasattr(layer, 'conv'):
                    channels.append(layer.conv.out_channels)
                elif hasattr(layer, 'out_channels'):
                    channels.append(layer.out_channels)
                else:
                    LOGGER.warning(f"无法确定层{idx}的输出通道数")
        
        # 如果获取失败或不完整，根据模型yaml推断
        if len(channels) != 3:
            LOGGER.warning(f"特征通道获取不完整，使用yaml配置推断")
            # 从模型yaml中获取配置
            if hasattr(model, 'yaml') and 'head' in model.yaml:
                head_config = model.yaml['head']
                # 查找对应层的配置
                # 第15层：C2fAttn [256, 128, 4]
                # 第18层：C2fAttn [512, 256, 8]  
                # 第21层：C2fAttn [1024, 512, 16]
                # 第二个参数是输出通道
                channels = []
                for layer_cfg in head_config:
                    if layer_cfg[0] in [15, 18, 21]:
                        if len(layer_cfg) >= 4 and isinstance(layer_cfg[3], list):
                            # args列表的第二个参数通常是输出通道
                            if len(layer_cfg[3]) >= 2:
                                channels.append(layer_cfg[3][1])
            
            # 如果还是失败，使用默认推断
            if len(channels) != 3:
                # 从最后一层(WorldDetect)推断
                detect_layer = model.model[-1]
                if hasattr(detect_layer, 'ch'):
                    channels = list(detect_layer.ch)
                else:
                    # 最后的回退：基于模型配置的scale
                    LOGGER.warning("使用默认通道配置")
                    # YOLOv8n: [64, 128, 256]
                    # YOLOv8x: [256, 512, 1024]
                    # 尝试从第一层推断scale
                    first_conv = model.model[0]
                    if hasattr(first_conv, 'conv') and hasattr(first_conv.conv, 'out_channels'):
                        base = first_conv.conv.out_channels  # n=16, x=80
                        if base <= 20:
                            channels = [64, 128, 256]  # n/s scale
                        else:
                            channels = [256, 512, 1024]  # x scale
                    else:
                        channels = [64, 128, 256]  # 默认为n
        
        LOGGER.info(f"检测到特征通道: {channels}")
        return channels
    
    def _extract_features(self, model, x, txt_feats=None):
        """
        从模型中提取中间层特征
        
        Args:
            model: YOLO模型
            x: 输入图像
            txt_feats: 文本特征（用于YOLO-World的attention模块）
        
        Returns:
            features: 特征列表 [P3, P4, P5]
            outputs: 模型输出
        """
        features = []
        feature_indices = [15, 18, 21]  # P3, P4, P5对应的层索引
        
        # 保存原始txt_feats用于WorldDetect
        ori_txt_feats = txt_feats.clone() if txt_feats is not None else None
        
        y = []
        for i, m in enumerate(model.model):
            if m.f != -1:  # if not from previous layer
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            
            # 检查是否需要特殊参数的层
            if hasattr(m, '__class__'):
                class_name = m.__class__.__name__
                
                if 'C2fAttn' in class_name:
                    # C2fAttn需要guide参数，shape应该是 [B, num_classes, embed_dim]
                    if txt_feats is not None:
                        x = m(x, txt_feats)
                    else:
                        # 如果没有文本特征，创建默认的txt_feats
                        batch_size = x.shape[0] if isinstance(x, torch.Tensor) else x[0].shape[0]
                        num_classes = 80  # 默认类别数
                        embed_dim = 512  # CLIP ViT-B/32的输出维度
                        guide = torch.zeros(batch_size, num_classes, embed_dim, device=x.device, dtype=x.dtype)
                        x = m(x, guide)
                
                elif 'WorldDetect' in class_name:
                    # WorldDetect需要text参数，使用原始txt_feats（未被ImagePoolingAttn修改的）
                    if ori_txt_feats is not None:
                        x = m(x, ori_txt_feats)
                    else:
                        # 创建默认的text特征
                        batch_size = x[0].shape[0] if isinstance(x, list) else x.shape[0]
                        num_classes = 80
                        embed_dim = 512
                        text = torch.zeros(batch_size, num_classes, embed_dim, device=x[0].device if isinstance(x, list) else x.device, dtype=x[0].dtype if isinstance(x, list) else x.dtype)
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
            
            # 保存需要的特征层
            if m.i in feature_indices:
                features.append(x)
        
        return features, x
    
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
                # 配置TQDM以确保动态单行更新
                pbar = TQDM(
                    enumerate(self.train_loader), 
                    total=nb,
                    dynamic_ncols=True,  # 动态调整宽度
                    leave=True,  # 完成后保留进度条
                    miniters=1,  # 最小更新间隔
                )
            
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
                
                # 前向传播 - 学生模型
                with autocast(self.amp):
                    batch = self.preprocess_batch(batch)
                    
                    # 获取文本特征（如果有）
                    txt_feats = batch.get("txt_feats", None)
                    
                    # 学生模型前向传播（带特征提取）
                    student_model = unwrap_model(self.model)
                    student_features, student_preds = self._extract_features(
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
                        teacher_features, teacher_preds = self._extract_features(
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
                    
                    # 渐进式蒸馏：根据训练进度调整权重
                    if self.progressive_distill:
                        progress = epoch / self.epochs
                        distill_weight = 1.0 - 0.3 * progress  # 蒸馏权重从1.0逐渐降到0.7
                    else:
                        distill_weight = 1.0
                    
                    total_distill_loss = distill_losses['total_distill'] * distill_weight
                    
                    # 总损失
                    self.loss = hard_loss + total_distill_loss
                    
                    if RANK != -1:
                        self.loss *= self.world_size
                    
                    # 更新损失项用于显示
                    self.loss_items = torch.cat([
                        hard_loss_items,
                        torch.tensor([total_distill_loss.item()], device=self.device)
                    ])
                    
                    self.tloss = self.loss_items if self.tloss is None else (self.tloss * i + self.loss_items) / (i + 1)

                # 反向传播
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

                # 日志
                if RANK in {-1, 0}:
                    loss_length = self.tloss.shape[0] if len(self.tloss.shape) else 1
                    
                    # 构建进度条描述信息（包含蒸馏损失）
                    if loss_length >= 4:
                        # 包含蒸馏损失的情况
                        desc = (
                            f"{epoch + 1}/{self.epochs} "
                            f"GPU:{self._get_memory():.1f}G "
                            f"box:{self.tloss[0]:.3f} "
                            f"cls:{self.tloss[1]:.3f} "
                            f"dfl:{self.tloss[2]:.3f} "
                            f"distill:{self.tloss[3]:.3f}"
                        )
                    else:
                        # 只有基础损失
                        desc = (
                            f"{epoch + 1}/{self.epochs} "
                            f"GPU:{self._get_memory():.1f}G "
                            f"box:{self.tloss[0]:.3f} "
                            f"cls:{self.tloss[1]:.3f} "
                            f"dfl:{self.tloss[2]:.3f}"
                        )
                    
                    # 使用set_postfix来显示额外信息，避免干扰主进度条
                    pbar.set_description(desc)
                    
                    # 添加额外信息到进度条右侧
                    pbar.set_postfix({
                        'img_size': batch["img"].shape[-1],
                        'instances': batch["cls"].shape[0]
                    })
                    
                    self.run_callbacks("on_batch_end")
                    if self.args.plots and ni in self.plot_idx:
                        self.plot_training_samples(batch, ni)

                self.run_callbacks("on_train_batch_end")

            self.lr = {f"lr/pg{ir}": x["lr"] for ir, x in enumerate(self.optimizer.param_groups)}

            self.run_callbacks("on_train_epoch_end")
            if RANK in {-1, 0}:
                final_epoch = epoch + 1 >= self.epochs
                self.ema.update_attr(self.model, include=["yaml", "nc", "args", "names", "stride", "class_weights"])

                # 验证
                if self.args.val or final_epoch or self.stopper.possible_stop or self.stop:
                    self._clear_memory(threshold=0.5)
                    self.metrics, self.fitness = self.validate()

            # NaN恢复
            if self._handle_nan_recovery(epoch):
                continue

            self.nan_recovery_attempts = 0
            if RANK in {-1, 0}:
                # 记录当前epoch的损失
                self._record_epoch_losses(epoch)
                
                # 实时绘制损失曲线
                if epoch > 0:  # 从第1个epoch开始绘图
                    self._plot_loss_curves()
                
                self.save_metrics(metrics={**self.label_loss_items(self.tloss), **self.metrics, **self.lr})
                self.stop |= self.stopper(epoch + 1, self.fitness) or final_epoch
                if self.args.time:
                    self.stop |= (time.time() - self.train_time_start) > (self.args.time * 3600)

                # 保存模型
                if self.args.save or final_epoch:
                    self.save_model()
                    self.run_callbacks("on_model_save")

            # 调度器
            t = time.time()
            self.epoch_time = t - self.epoch_time_start
            self.epoch_time_start = t
            if self.args.time:
                import math
                mean_epoch_time = (t - self.train_time_start) / (epoch - self.start_epoch + 1)
                self.epochs = self.args.epochs = math.ceil(self.args.time * 3600 / mean_epoch_time)
                self._setup_scheduler()
                self.scheduler.last_epoch = self.epoch
                self.stop |= epoch >= self.epochs
            
            self.run_callbacks("on_fit_epoch_end")
            self._clear_memory(0.5)

            # 早停
            if RANK != -1:
                broadcast_list = [self.stop if RANK == 0 else None]
                torch.distributed.broadcast_object_list(broadcast_list, 0)
                self.stop = broadcast_list[0]
            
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
        
        Args:
            outputs: 模型原始输出（WorldDetect训练模式下返回列表）
        
        Returns:
            (cls_logits, box_preds, dfl_preds) 元组
        """
        # WorldDetect训练模式输出：列表 [P3, P4, P5]
        # 每个元素shape: [B, no, H, W]，其中 no = reg_max*4 + nc 或 no = 4 + nc
        
        if isinstance(outputs, (list, tuple)):
            # 使用实际的nc值（从数据配置中获取）
            nc = self.data.get('nc', 10)  # 实际类别数
            reg_max = 16  # DFL的reg_max参数
            
            cls_logits_list = []
            box_preds_list = []
            dfl_preds_list = []
            
            for out in outputs:
                # 检查out是否也是列表（可能是嵌套结构）
                if isinstance(out, (list, tuple)):
                    # 如果是列表，取第一个元素
                    out = out[0] if len(out) > 0 else out
                
                # 确保out是张量
                if not isinstance(out, torch.Tensor):
                    LOGGER.warning(f"跳过非张量输出: {type(out)}")
                    continue
                # out shape应该是: [B, no, H, W] where no = reg_max*4 + nc
                # 但有时可能已经被reshape为其他格式，需要检查
                
                if len(out.shape) == 4:
                    # 标准格式: [B, no, H, W]
                    B, no, H, W = out.shape
                    # Reshape: [B, no, H, W] -> [B, no, H*W] -> [B, H*W, no]
                    out = out.view(B, no, -1).permute(0, 2, 1)  # [B, H*W, no]
                elif len(out.shape) == 3:
                    # 已经被reshape: [B, H*W, no] 或 [B, no, H*W]
                    B = out.shape[0]
                    if out.shape[2] == (reg_max * 4 + nc):
                        # 格式: [B, H*W, no] - 已经是正确格式
                        pass
                    else:
                        # 格式: [B, no, H*W] - 需要转置
                        out = out.permute(0, 2, 1)  # [B, H*W, no]
                else:
                    LOGGER.warning(f"意外的输出形状: {out.shape}")
                    continue
                
                # 检查输出格式
                last_dim = out.shape[-1]
                
                # 两种可能的格式：
                # 1. 完整DFL格式: reg_max*4 + nc (例如 74 = 64 + 10)
                # 2. 简化格式: 4 + nc (例如 14 = 4 + 10)
                
                if last_dim == reg_max * 4 + nc:
                    # 完整DFL格式
                    dfl = out[..., :reg_max*4]  # [B, H*W, reg_max*4]
                    cls = out[..., reg_max*4:]  # [B, H*W, nc]
                    # Box预测需要从DFL解码（这里简化处理）
                    box = torch.zeros(out.shape[0], out.shape[1], 4, device=out.device, dtype=out.dtype)
                    
                elif last_dim == 4 + nc:
                    # 简化格式（没有DFL）
                    box = out[..., :4]  # [B, H*W, 4]
                    cls = out[..., 4:]  # [B, H*W, nc]
                    # 没有DFL，创建空的DFL张量
                    dfl = torch.zeros(out.shape[0], out.shape[1], reg_max*4, device=out.device, dtype=out.dtype)
                    
                else:
                    # 尝试其他可能的格式
                    LOGGER.warning(f"输出维度不匹配任何已知格式: 实际{last_dim}, 期望{reg_max*4+nc}或{4+nc}")
                    
                    # 尝试猜测格式
                    if last_dim > nc:
                        # 假设前面是box相关，后面是分类
                        box_dim = last_dim - nc
                        if box_dim == 4:
                            # 简化格式
                            box = out[..., :4]
                            cls = out[..., 4:]
                            dfl = torch.zeros(out.shape[0], out.shape[1], reg_max*4, device=out.device, dtype=out.dtype)
                        elif box_dim == reg_max * 4:
                            # DFL格式
                            dfl = out[..., :reg_max*4]
                            cls = out[..., reg_max*4:]
                            box = torch.zeros(out.shape[0], out.shape[1], 4, device=out.device, dtype=out.dtype)
                        else:
                            LOGGER.warning(f"跳过未知格式的输出")
                            continue
                    else:
                        LOGGER.warning(f"跳过此输出，维度太小")
                        continue
                
                cls_logits_list.append(cls)
                box_preds_list.append(box)
                dfl_preds_list.append(dfl)
            
            # 检查列表是否为空
            if not cls_logits_list:
                LOGGER.error("没有有效的输出可以解析！")
                # 返回空张量
                B = outputs[0].shape[0] if len(outputs) > 0 else 1
                return (
                    torch.zeros(B, 0, nc, device=self.device),
                    torch.zeros(B, 0, 4, device=self.device),
                    torch.zeros(B, 0, reg_max*4, device=self.device)
                )
            
            # 合并所有尺度 [B, H1*W1 + H2*W2 + H3*W3, ...]
            cls_logits = torch.cat(cls_logits_list, dim=1)
            box_preds = torch.cat(box_preds_list, dim=1)
            dfl_preds = torch.cat(dfl_preds_list, dim=1)
            
            return (cls_logits, box_preds, dfl_preds)
        else:
            # 单一输出张量（不应该出现）
            return self._parse_single_output(outputs)
    
    def _parse_single_output(self, output):
        """解析单一输出张量"""
        nc = self.data.get('nc', 80)
        
        # 简化版：假设输出已经是正确格式
        # 实际使用时可能需要根据模型调整
        cls_logits = output[..., 4:4+nc]
        box_preds = output[..., :4]
        dfl_preds = output[..., 4+nc:] if output.shape[-1] > 4+nc else None
        
        return (cls_logits, box_preds, dfl_preds)
    
    def validate(self):
        """
        重写验证方法以处理损失项维度不匹配问题
        
        在知识蒸馏训练中，训练时的loss_items包含4个元素（3个基础损失 + 1个蒸馏损失），
        但验证时模型只返回3个基础损失（因为验证时没有教师模型）。
        为了避免维度不匹配错误，需要临时调整loss_items。
        """
        # 临时保存训练时的损失项
        original_loss_items = None
        original_tloss = None
        
        # 检查是否有额外的蒸馏损失项需要临时移除
        if hasattr(self, 'loss_items') and self.loss_items is not None:
            if len(self.loss_items) > len(self.loss_names):
                # 保存原始的loss_items（包含蒸馏损失）
                original_loss_items = self.loss_items.clone()
                # 只保留前len(self.loss_names)个损失项（基础损失）
                self.loss_items = self.loss_items[:len(self.loss_names)]
        
        # 同样处理tloss
        if hasattr(self, 'tloss') and self.tloss is not None:
            if len(self.tloss) > len(self.loss_names):
                original_tloss = self.tloss.clone()
                self.tloss = self.tloss[:len(self.loss_names)]
        
        try:
            # 调用父类验证方法
            metrics, fitness = super().validate()
        finally:
            # 恢复原始损失项
            if original_loss_items is not None:
                self.loss_items = original_loss_items
            if original_tloss is not None:
                self.tloss = original_tloss
        
        return metrics, fitness
    
    def label_loss_items(self, loss_items: list[float] | None = None, prefix: str = "train"):
        """
        返回带标签的损失项字典
        扩展以包含蒸馏损失（仅在训练时）
        """
        keys = [f"{prefix}/{x}" for x in self.loss_names]
        
        # 只在训练时添加蒸馏损失项
        if prefix == "train" and loss_items is not None and len(loss_items) > len(self.loss_names):
            keys.append(f"{prefix}/distill_loss")  # 添加蒸馏损失
        
        if loss_items is not None:
            # 确保长度匹配
            if len(loss_items) > len(keys):
                loss_items = loss_items[:len(keys)]
            elif len(loss_items) < len(keys):
                # 如果损失项不足，补零
                loss_items = list(loss_items) + [0.0] * (len(keys) - len(loss_items))
            
            loss_items = [round(float(x), 5) for x in loss_items]
            return dict(zip(keys, loss_items))
        else:
            return keys
    
    def _record_epoch_losses(self, epoch):
        """
        记录当前epoch的各项损失
        
        Args:
            epoch: 当前epoch编号
        """
        self.loss_history['epoch'].append(epoch)
        
        # 记录训练损失（tloss是batch平均后的损失）
        if hasattr(self, 'tloss') and self.tloss is not None:
            tloss = self.tloss.cpu().numpy() if isinstance(self.tloss, torch.Tensor) else self.tloss
            
            # 训练损失通常包含：box_loss, cls_loss, dfl_loss, distill_loss
            if len(tloss) >= 3:
                self.loss_history['train_box_loss'].append(float(tloss[0]))
                self.loss_history['train_cls_loss'].append(float(tloss[1]))
                self.loss_history['train_dfl_loss'].append(float(tloss[2]))
                
                # 总训练损失（不包括蒸馏损失）
                train_loss = float(tloss[0] + tloss[1] + tloss[2])
                self.loss_history['train_loss'].append(train_loss)
                
                # 蒸馏损失（如果存在）
                if len(tloss) >= 4:
                    self.loss_history['train_distill_loss'].append(float(tloss[3]))
                else:
                    self.loss_history['train_distill_loss'].append(0.0)
            else:
                # 如果损失项数量不足，填充0
                self.loss_history['train_box_loss'].append(0.0)
                self.loss_history['train_cls_loss'].append(0.0)
                self.loss_history['train_dfl_loss'].append(0.0)
                self.loss_history['train_loss'].append(0.0)
                self.loss_history['train_distill_loss'].append(0.0)
        else:
            # 如果没有tloss，填充0
            self.loss_history['train_box_loss'].append(0.0)
            self.loss_history['train_cls_loss'].append(0.0)
            self.loss_history['train_dfl_loss'].append(0.0)
            self.loss_history['train_loss'].append(0.0)
            self.loss_history['train_distill_loss'].append(0.0)
        
        # 记录验证损失
        if hasattr(self, 'metrics') and self.metrics is not None:
            # 从metrics中提取验证损失
            val_box = self.metrics.get('val/box_loss', 0.0)
            val_cls = self.metrics.get('val/cls_loss', 0.0)
            val_dfl = self.metrics.get('val/dfl_loss', 0.0)
            
            self.loss_history['val_box_loss'].append(float(val_box))
            self.loss_history['val_cls_loss'].append(float(val_cls))
            self.loss_history['val_dfl_loss'].append(float(val_dfl))
            self.loss_history['val_loss'].append(float(val_box + val_cls + val_dfl))
        else:
            self.loss_history['val_box_loss'].append(0.0)
            self.loss_history['val_cls_loss'].append(0.0)
            self.loss_history['val_dfl_loss'].append(0.0)
            self.loss_history['val_loss'].append(0.0)
        
        # 计算平滑损失（移动平均）
        if len(self.loss_history['train_loss']) >= self.smooth_window:
            smooth_train = np.mean(self.loss_history['train_loss'][-self.smooth_window:])
            self.loss_history['smooth_train_loss'].append(float(smooth_train))
        else:
            # 如果数据不足，使用当前值
            smooth_train = np.mean(self.loss_history['train_loss'])
            self.loss_history['smooth_train_loss'].append(float(smooth_train))
        
        if len(self.loss_history['val_loss']) >= self.smooth_window:
            smooth_val = np.mean(self.loss_history['val_loss'][-self.smooth_window:])
            self.loss_history['smooth_val_loss'].append(float(smooth_val))
        else:
            smooth_val = np.mean(self.loss_history['val_loss'])
            self.loss_history['smooth_val_loss'].append(float(smooth_val))
        
        # 打印当前epoch的损失信息（精简版，避免干扰进度条）
        LOGGER.info(
            f"Epoch {epoch} | "
            f"Train: {self.loss_history['train_loss'][-1]:.4f} "
            f"(box:{self.loss_history['train_box_loss'][-1]:.3f} "
            f"cls:{self.loss_history['train_cls_loss'][-1]:.3f} "
            f"dfl:{self.loss_history['train_dfl_loss'][-1]:.3f} "
            f"dist:{self.loss_history['train_distill_loss'][-1]:.3f}) | "
            f"Val: {self.loss_history['val_loss'][-1]:.4f} | "
            f"Smooth T/V: {self.loss_history['smooth_train_loss'][-1]:.4f}/"
            f"{self.loss_history['smooth_val_loss'][-1]:.4f}"
        )
    
    def _plot_loss_curves(self):
        """
        实时绘制损失曲线图
        包括训练损失、验证损失、平滑损失等
        """
        try:
            # 设置matplotlib使用非交互式后端（避免阻塞）
            plt.switch_backend('Agg')
            
            epochs = self.loss_history['epoch']
            if len(epochs) == 0:
                return
            
            # 创建保存目录
            save_dir = Path(self.save_dir) / 'loss_curves'
            save_dir.mkdir(parents=True, exist_ok=True)
            
            # 创建图表
            fig, axes = plt.subplots(2, 2, figsize=(16, 12))
            fig.suptitle('Knowledge Distillation Training Loss Curves', fontsize=16, fontweight='bold')
            
            # 图1：总体训练和验证损失对比
            ax1 = axes[0, 0]
            ax1.plot(epochs, self.loss_history['train_loss'], 'b-', label='Train Loss', linewidth=1, alpha=0.6)
            ax1.plot(epochs, self.loss_history['val_loss'], 'r-', label='Val Loss', linewidth=1, alpha=0.6)
            ax1.plot(epochs, self.loss_history['smooth_train_loss'], 'b-', label='Smooth Train Loss', linewidth=2)
            ax1.plot(epochs, self.loss_history['smooth_val_loss'], 'r-', label='Smooth Val Loss', linewidth=2)
            ax1.set_xlabel('Epoch', fontsize=12)
            ax1.set_ylabel('Loss', fontsize=12)
            ax1.set_title('Overall Loss (Train vs Val)', fontsize=14, fontweight='bold')
            ax1.legend(loc='upper right')
            ax1.grid(True, alpha=0.3)
            
            # 图2：训练损失详细分解
            ax2 = axes[0, 1]
            ax2.plot(epochs, self.loss_history['train_box_loss'], 'g-', label='Box Loss', linewidth=1.5)
            ax2.plot(epochs, self.loss_history['train_cls_loss'], 'orange', label='Cls Loss', linewidth=1.5)
            ax2.plot(epochs, self.loss_history['train_dfl_loss'], 'purple', label='DFL Loss', linewidth=1.5)
            ax2.plot(epochs, self.loss_history['train_distill_loss'], 'm-', label='Distill Loss', linewidth=2)
            ax2.set_xlabel('Epoch', fontsize=12)
            ax2.set_ylabel('Loss', fontsize=12)
            ax2.set_title('Training Loss Components', fontsize=14, fontweight='bold')
            ax2.legend(loc='upper right')
            ax2.grid(True, alpha=0.3)
            
            # 图3：验证损失详细分解
            ax3 = axes[1, 0]
            ax3.plot(epochs, self.loss_history['val_box_loss'], 'g-', label='Val Box Loss', linewidth=1.5)
            ax3.plot(epochs, self.loss_history['val_cls_loss'], 'orange', label='Val Cls Loss', linewidth=1.5)
            ax3.plot(epochs, self.loss_history['val_dfl_loss'], 'purple', label='Val DFL Loss', linewidth=1.5)
            ax3.set_xlabel('Epoch', fontsize=12)
            ax3.set_ylabel('Loss', fontsize=12)
            ax3.set_title('Validation Loss Components', fontsize=14, fontweight='bold')
            ax3.legend(loc='upper right')
            ax3.grid(True, alpha=0.3)
            
            # 图4：平滑损失对比（重点关注）
            ax4 = axes[1, 1]
            ax4.plot(epochs, self.loss_history['smooth_train_loss'], 'b-', label=f'Smooth Train (window={self.smooth_window})', linewidth=2.5)
            ax4.plot(epochs, self.loss_history['smooth_val_loss'], 'r-', label=f'Smooth Val (window={self.smooth_window})', linewidth=2.5)
            ax4.set_xlabel('Epoch', fontsize=12)
            ax4.set_ylabel('Smoothed Loss', fontsize=12)
            ax4.set_title('Smoothed Loss Curves', fontsize=14, fontweight='bold')
            ax4.legend(loc='upper right')
            ax4.grid(True, alpha=0.3)
            
            # 添加当前最佳值标注
            if self.loss_history['smooth_val_loss']:
                min_val_loss = min(self.loss_history['smooth_val_loss'])
                min_val_epoch = epochs[self.loss_history['smooth_val_loss'].index(min_val_loss)]
                ax4.axhline(y=min_val_loss, color='r', linestyle='--', alpha=0.5, linewidth=1)
                ax4.text(0.02, 0.98, f'Best Val Loss: {min_val_loss:.4f} @ Epoch {min_val_epoch}',
                        transform=ax4.transAxes, fontsize=10, verticalalignment='top',
                        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
            
            plt.tight_layout()
            
            # 保存图像
            plot_path = save_dir / 'loss_curves_realtime.png'
            plt.savefig(plot_path, dpi=200, bbox_inches='tight')
            plt.close(fig)
            
            # 保存损失历史到CSV文件（方便后续分析）
            csv_path = save_dir / 'loss_history.csv'
            with open(csv_path, 'w', encoding='utf-8') as f:
                # 写入表头
                f.write('Epoch,Train_Loss,Train_Box,Train_Cls,Train_DFL,Train_Distill,'
                       'Val_Loss,Val_Box,Val_Cls,Val_DFL,Smooth_Train,Smooth_Val\n')
                # 写入数据
                for i in range(len(epochs)):
                    f.write(f"{epochs[i]},"
                           f"{self.loss_history['train_loss'][i]:.6f},"
                           f"{self.loss_history['train_box_loss'][i]:.6f},"
                           f"{self.loss_history['train_cls_loss'][i]:.6f},"
                           f"{self.loss_history['train_dfl_loss'][i]:.6f},"
                           f"{self.loss_history['train_distill_loss'][i]:.6f},"
                           f"{self.loss_history['val_loss'][i]:.6f},"
                           f"{self.loss_history['val_box_loss'][i]:.6f},"
                           f"{self.loss_history['val_cls_loss'][i]:.6f},"
                           f"{self.loss_history['val_dfl_loss'][i]:.6f},"
                           f"{self.loss_history['smooth_train_loss'][i]:.6f},"
                           f"{self.loss_history['smooth_val_loss'][i]:.6f}\n")
            
            # 只在特定epoch打印日志，避免干扰进度条
            current_epoch = epochs[-1]
            if current_epoch % 10 == 0 or current_epoch == epochs[-1]:
                LOGGER.info(f"Loss curves saved: {plot_path} | CSV: {csv_path}")
            
        except Exception as e:
            LOGGER.warning(f"绘制损失曲线时出错: {e}")

