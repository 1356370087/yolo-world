"""
Distillation trainer for image-only YOLO-World training.
"""

import math
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from torch import nn

try:
    import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover - optional dependency for plotting only
    plt = None

from distillation_loss import CombinedDistillationLoss, FeatureDistillationModule
from ultralytics.models.yolo.world.train_world import WorldTrainerFromScratch
from ultralytics.nn.tasks import WorldModel
from ultralytics.utils import DEFAULT_CFG, LOCAL_RANK, LOGGER, RANK, TQDM, callbacks, colorstr
from ultralytics.utils.checks import check_amp, check_imgsz
from ultralytics.utils.torch_utils import (
    TORCH_2_4,
    EarlyStopping,
    ModelEMA,
    attempt_compile,
    autocast,
    unwrap_model,
)

warnings.filterwarnings("ignore")


class DistillationTrainer(WorldTrainerFromScratch):
    """Trainer that adds teacher-student distillation on top of YOLO-World."""

    GENERIC_TEACHER_FILENAMES = {"best", "last"}
    KNOWN_WORLD_CONFIGS = {
        "yolov8s-world": "yolov8s-worldv2.yaml",
        "yolov8m-world": "yolov8m-worldv2.yaml",
        "yolov8l-world": "yolov8l-worldv2.yaml",
        "yolov8x-world": "yolov8x-worldv2.yaml",
    }

    def __init__(self, cfg=DEFAULT_CFG, overrides: dict[str, Any] | None = None, _callbacks=None):
        if overrides is None:
            overrides = {}
        if "teacher_model" not in overrides:
            raise ValueError("Missing required distillation argument: 'teacher_model'")

        self.teacher_model_path = overrides.pop("teacher_model")
        self.teacher_cfg_override = overrides.pop("teacher_cfg", None)
        self.distill_temperature = overrides.pop("distill_temperature", 3.0)
        self.alpha_feature = overrides.pop("alpha_feature", 2.0)
        self.alpha_response = overrides.pop("alpha_response", 1.0)
        self.alpha_relation = overrides.pop("alpha_relation", 0.0)
        self.alpha_hard = overrides.pop("alpha_hard", 0.5)
        self.use_attention = overrides.pop("use_attention", True)
        self.progressive_distill = overrides.pop("progressive_distill", True)

        super().__init__(cfg, overrides, _callbacks)

        self.teacher_model = None
        self.distill_criterion = None
        self.feature_distill_module = None
        self.teacher_model_spec = {}
        self.response_distill_enabled = False
        self.latest_distill_metrics = {}
        self.student_feature_indices = []
        self.teacher_feature_indices = []
        self.student_feature_handles = []
        self.teacher_feature_handles = []
        self.student_feature_outputs = {}
        self.teacher_feature_outputs = {}
        self.class_txt_feats = None
        self._warned_missing_txt_feats = False
        self.loss_plot_interval = 10

        self.loss_history = {
            "epoch": [],
            "train_loss": [],
            "train_box_loss": [],
            "train_cls_loss": [],
            "train_dfl_loss": [],
            "train_distill_loss": [],
            "val_loss": [],
            "val_box_loss": [],
            "val_cls_loss": [],
            "val_dfl_loss": [],
            "smooth_train_loss": [],
            "smooth_val_loss": [],
        }
        self.smooth_window = 5

    @staticmethod
    def _normalize_state_dict_keys(state_dict):
        return {
            key[7:] if isinstance(key, str) and key.startswith("module.") else key: value
            for key, value in state_dict.items()
        }

    @staticmethod
    def _extract_teacher_checkpoint(teacher_ckpt):
        teacher_state_dict = None
        teacher_obj = None
        if "ema" in teacher_ckpt and teacher_ckpt["ema"] is not None:
            teacher_obj = teacher_ckpt["ema"]
            teacher_state_dict = teacher_obj.float().state_dict() if hasattr(teacher_obj, "state_dict") else teacher_obj
        elif "model" in teacher_ckpt and teacher_ckpt["model"] is not None:
            teacher_obj = teacher_ckpt["model"]
            teacher_state_dict = teacher_obj.float().state_dict() if hasattr(teacher_obj, "state_dict") else teacher_obj
        else:
            teacher_state_dict = teacher_ckpt
        return DistillationTrainer._normalize_state_dict_keys(teacher_state_dict), teacher_obj

    @staticmethod
    def _pick_first_cfg(*values):
        for value in values:
            if isinstance(value, (dict, str)) and value:
                return value
        return None

    @staticmethod
    def _pick_first_int(*values):
        for value in values:
            if isinstance(value, bool):
                continue
            if isinstance(value, int):
                return int(value)
        return None

    @classmethod
    def _infer_model_cfg(cls, model_path):
        model_name = Path(str(model_path)).name.lower()
        stem = Path(str(model_path)).stem.lower()
        for model_key, config_name in cls.KNOWN_WORLD_CONFIGS.items():
            if model_key in model_name:
                return config_name, f"filename:{model_key}"
        if stem in cls.GENERIC_TEACHER_FILENAMES or stem.startswith("epoch"):
            raise ValueError(
                "Unable to determine teacher model config from a generic checkpoint filename "
                f"'{model_name}'. Please provide --teacher_cfg explicitly."
            )
        raise ValueError(
            f"Unable to determine teacher model config from '{model_name}'. Please provide --teacher_cfg explicitly."
        )

    @staticmethod
    def _resolve_cfg_from_args(args):
        if not isinstance(args, dict):
            return None, None
        for key in ("model", "cfg"):
            value = args.get(key)
            if isinstance(value, (str, dict)) and value:
                return value, f"args.{key}"
        return None, None

    @classmethod
    def _resolve_teacher_model_spec(cls, teacher_ckpt, teacher_path, explicit_cfg=None):
        teacher_state_dict, teacher_obj = cls._extract_teacher_checkpoint(teacher_ckpt)
        teacher_yaml = getattr(teacher_obj, "yaml", None)
        teacher_args = getattr(teacher_obj, "args", None)
        train_args = teacher_ckpt.get("train_args") if isinstance(teacher_ckpt, dict) else None

        if explicit_cfg:
            cfg = explicit_cfg
            cfg_source = "explicit.teacher_cfg"
        else:
            cfg = cls._pick_first_cfg(teacher_yaml)
            cfg_source = "checkpoint.yaml" if cfg is not None else None
            if cfg is None:
                cfg, cfg_source = cls._resolve_cfg_from_args(teacher_args)
            if cfg is None:
                cfg, cfg_source = cls._resolve_cfg_from_args(train_args)
            if cfg is None:
                cfg, cfg_source = cls._infer_model_cfg(teacher_path)

        head = None
        if hasattr(teacher_obj, "model") and teacher_obj.model:
            head = teacher_obj.model[-1]
        yaml_nc = teacher_yaml.get("nc") if isinstance(teacher_yaml, dict) else None
        args_nc = teacher_args.get("nc") if isinstance(teacher_args, dict) else None
        train_args_nc = train_args.get("nc") if isinstance(train_args, dict) else None
        if hasattr(head, "nc"):
            nc = int(head.nc)
            nc_source = "checkpoint.head.nc"
        else:
            nc = cls._pick_first_int(yaml_nc, args_nc, train_args_nc)
            nc_source = "checkpoint.yaml.nc" if yaml_nc is not None else "args.nc" if args_nc is not None else "train_args.nc"
        return {
            "cfg": cfg,
            "cfg_source": cfg_source,
            "nc": nc,
            "nc_source": nc_source if nc is not None else None,
            "state_dict": teacher_state_dict,
        }

    @staticmethod
    def _build_checked_state_dict(model_state, teacher_state_dict, head_prefix):
        loadable = {}
        missing_head = []
        mismatched_head = []

        for key, value in model_state.items():
            teacher_value = teacher_state_dict.get(key)
            if teacher_value is None:
                if key.startswith(head_prefix):
                    missing_head.append(key)
                continue
            if teacher_value.shape != value.shape:
                if key.startswith(head_prefix):
                    mismatched_head.append((key, tuple(value.shape), tuple(teacher_value.shape)))
                continue
            loadable[key] = teacher_value

        if missing_head or mismatched_head:
            details = []
            if missing_head:
                details.append(f"missing head keys: {missing_head[:5]}")
            if mismatched_head:
                mismatch_msg = ", ".join(f"{key} expected {exp} got {got}" for key, exp, got in mismatched_head[:5])
                details.append(f"shape mismatch: {mismatch_msg}")
            raise RuntimeError("Teacher checkpoint is incompatible with the detection head: " + "; ".join(details))

        return loadable

    @staticmethod
    def _get_detection_head(model):
        model_core = unwrap_model(model)
        if not hasattr(model_core, "model") or not model_core.model:
            raise RuntimeError("Model does not expose a detection head for distillation.")
        return model_core.model[-1]

    @classmethod
    def _get_head_metadata(cls, model):
        head = cls._get_detection_head(model)
        nc = getattr(head, "nc", None)
        reg_max = getattr(head, "reg_max", None)
        nl = getattr(head, "nl", None)
        if nc is None or reg_max is None or nl is None:
            raise RuntimeError(
                "Response distillation requires a YOLO-style detection head exposing "
                f"'nc', 'reg_max' and 'nl', got {type(head).__name__}."
            )
        return {"type": type(head).__name__, "nc": int(nc), "reg_max": int(reg_max), "nl": int(nl)}

    def _configure_response_distillation(self):
        if self.alpha_response <= 0:
            self.response_distill_enabled = False
            LOGGER.info(f"{colorstr('Response distill:')} disabled (alpha_response <= 0)")
            return

        student_meta = self._get_head_metadata(self.model)
        teacher_meta = self._get_head_metadata(self.teacher_model)
        if student_meta["type"] != teacher_meta["type"]:
            raise RuntimeError(
                "Response distillation requires matching head type, got "
                f"{student_meta['type']} vs {teacher_meta['type']}."
            )
        if student_meta["nc"] != teacher_meta["nc"]:
            raise RuntimeError(
                "Response distillation requires matching class count, got "
                f"{student_meta['nc']} vs {teacher_meta['nc']}."
            )
        if student_meta["reg_max"] != teacher_meta["reg_max"]:
            raise RuntimeError(
                "Response distillation requires matching reg_max, got "
                f"{student_meta['reg_max']} vs {teacher_meta['reg_max']}."
            )
        if student_meta["nl"] != teacher_meta["nl"]:
            raise RuntimeError(
                "Response distillation requires matching detection levels, got "
                f"{student_meta['nl']} vs {teacher_meta['nl']}."
            )

        self.response_distill_enabled = True
        LOGGER.info(
            f"{colorstr('Response distill:')} enabled "
            f"(head={student_meta['type']}, nc={student_meta['nc']}, "
            f"reg_max={student_meta['reg_max']}, levels={student_meta['nl']})"
        )

    def _load_teacher_model(self):
        LOGGER.info(f"{colorstr('Teacher model:')} loading {self.teacher_model_path}...")
        teacher_ckpt = torch.load(self.teacher_model_path, map_location="cpu")
        self.teacher_model_spec = self._resolve_teacher_model_spec(
            teacher_ckpt, self.teacher_model_path, explicit_cfg=self.teacher_cfg_override
        )

        LOGGER.info(
            f"{colorstr('Teacher config:')} source={self.teacher_model_spec['cfg_source']} "
            f"nc_source={self.teacher_model_spec.get('nc_source') or 'unspecified'}"
        )

        self.teacher_model = WorldModel(
            self.teacher_model_spec["cfg"],
            ch=self.data["channels"],
            nc=self.teacher_model_spec.get("nc"),
            verbose=RANK == -1,
        )

        model_state = self.teacher_model.state_dict()
        head_prefix = f"model.{len(self.teacher_model.model) - 1}."
        checked_state = self._build_checked_state_dict(model_state, self.teacher_model_spec["state_dict"], head_prefix)
        missing, unexpected = self.teacher_model.load_state_dict(checked_state, strict=False)
        unexpected_head = [key for key in unexpected if key.startswith(head_prefix)]
        if unexpected_head:
            raise RuntimeError(f"Unexpected teacher head keys: {unexpected_head}")

        missing_non_head = [key for key in missing if not key.startswith(head_prefix)]
        if missing_non_head:
            LOGGER.warning(f"Teacher checkpoint is missing non-critical keys: {missing_non_head[:5]}")

        self.teacher_model = self.teacher_model.to(self.device)
        self.teacher_model.eval()
        for param in self.teacher_model.parameters():
            param.requires_grad = False

        LOGGER.info(f"{colorstr('Teacher model:')} loaded, checked, and frozen")

    def _setup_feature_hooks(self):
        student_model = unwrap_model(self.model)
        teacher_model = unwrap_model(self.teacher_model)
        self.student_feature_indices = self._infer_feature_layer_indices(student_model)
        self.teacher_feature_indices = self._infer_feature_layer_indices(teacher_model)

        self._remove_feature_hooks()
        self.student_feature_handles = self._register_feature_hooks(
            student_model, self.student_feature_indices, self.student_feature_outputs
        )
        self.teacher_feature_handles = self._register_feature_hooks(
            teacher_model, self.teacher_feature_indices, self.teacher_feature_outputs
        )

        LOGGER.info(
            f"{colorstr('Distill features:')} student layers={self.student_feature_indices}, "
            f"teacher layers={self.teacher_feature_indices}"
        )

    def _infer_feature_layer_indices(self, model):
        model_core = unwrap_model(model)
        fallback = [idx for idx in [15, 18, 21] if 0 <= idx < len(model_core.model)]
        save_indices = [idx for idx in getattr(model_core, "save", []) if 0 <= idx < len(model_core.model)]
        unique_save = list(dict.fromkeys(save_indices))
        return unique_save[-3:] if len(unique_save) >= 3 else fallback

    def _register_feature_hooks(self, model, indices, storage):
        model_core = unwrap_model(model)
        handles = []

        def hook_factory(index):
            def _hook(_, __, output):
                storage[index] = self._extract_hook_tensor(output)

            return _hook

        for idx in indices:
            handles.append(model_core.model[idx].register_forward_hook(hook_factory(idx)))
        return handles

    def _remove_feature_hooks(self):
        for handle in self.student_feature_handles + self.teacher_feature_handles:
            handle.remove()
        self.student_feature_handles = []
        self.teacher_feature_handles = []

    def _extract_hook_tensor(self, output):
        if isinstance(output, torch.Tensor):
            return output
        if isinstance(output, (list, tuple)):
            for item in output:
                if isinstance(item, torch.Tensor):
                    return item
        return None

    def _gather_hook_features(self, storage, indices):
        return [storage[idx] for idx in indices if idx in storage and isinstance(storage[idx], torch.Tensor)]

    def _guess_layer_channels(self, layer):
        for attr in ("out_channels", "c2"):
            value = getattr(layer, attr, None)
            if isinstance(value, int):
                return value
        for attr in ("cv2", "cv3", "conv"):
            module = getattr(layer, attr, None)
            if module is None:
                continue
            if hasattr(module, "conv") and hasattr(module.conv, "out_channels"):
                return module.conv.out_channels
            if hasattr(module, "out_channels"):
                return module.out_channels
        return None

    def _get_feature_channels(self, model, indices):
        model_core = unwrap_model(model)
        channels = [self._guess_layer_channels(model_core.model[idx]) for idx in indices]
        if all(isinstance(ch, int) for ch in channels):
            return channels

        txt_feats = self._build_class_txt_feats(batch_size=1, dtype=next(model_core.parameters()).dtype)
        if txt_feats is None:
            nc = getattr(model_core.model[-1], "nc", max(int(self.data.get("nc", 80)), 1))
            txt_feats = torch.zeros(1, nc, 512, device=self.device, dtype=next(model_core.parameters()).dtype)
        img_size = max(32, min(int(self.args.imgsz), 64))
        dummy = torch.zeros(1, self.data["channels"], img_size, img_size, device=self.device, dtype=txt_feats.dtype)
        storage = {}
        handles = self._register_feature_hooks(model_core, indices, storage)
        training_state = model_core.training
        try:
            with torch.no_grad():
                model_core.eval()
                model_core(dummy, txt_feats=txt_feats)
        finally:
            for handle in handles:
                handle.remove()
            model_core.train(training_state)

        inferred = self._gather_hook_features(storage, indices)
        if len(inferred) == len(indices):
            return [feat.shape[1] for feat in inferred]
        raise RuntimeError(f"Failed to infer feature channels for layers {indices}")

    def _build_class_txt_feats(self, batch_size=None, dtype=None):
        if self.class_txt_feats is None:
            names = self._get_class_names()
            if names:
                try:
                    self.class_txt_feats = unwrap_model(self.model).get_text_pe(
                        names, batch=max(len(names), 1), cache_clip_model=False
                    ).to(self.device)
                except Exception as exc:
                    LOGGER.warning(f"Failed to build class text embeddings from dataset names: {exc}")
                    self.class_txt_feats = None
            else:
                self.class_txt_feats = None

        if self.class_txt_feats is None:
            return None

        txt_feats = self.class_txt_feats
        if batch_size is not None and txt_feats.shape[0] != batch_size:
            txt_feats = txt_feats.expand(batch_size, -1, -1)
        if dtype is not None:
            txt_feats = txt_feats.to(dtype=dtype)
        return txt_feats

    def _get_class_names(self):
        names = self.data.get("names", [])
        if isinstance(names, dict):
            names = list(names.values())
        return [str(name).split("/", 1)[0] for name in names]

    def _resolve_txt_feats(self, batch):
        batch_size = batch["img"].shape[0]
        model_dtype = next(unwrap_model(self.model).parameters()).dtype

        txt_feats = batch.get("txt_feats")
        if isinstance(txt_feats, torch.Tensor) and txt_feats.numel() > 0:
            txt_feats = txt_feats.to(self.device, dtype=model_dtype, non_blocking=self.device.type == "cuda")
            if txt_feats.shape[0] != batch_size:
                txt_feats = txt_feats.expand(batch_size, -1, -1)
            return txt_feats

        txt_feats = self._build_class_txt_feats(batch_size=batch_size, dtype=model_dtype)
        if txt_feats is not None:
            return txt_feats

        nc = getattr(unwrap_model(self.model).model[-1], "nc", max(int(self.data.get("nc", 80)), 1))
        if not self._warned_missing_txt_feats:
            LOGGER.warning("No txt_feats in batch and failed to build class text embeddings; using zero text features.")
            self._warned_missing_txt_feats = True
        return torch.zeros(batch_size, nc, 512, device=self.device, dtype=model_dtype)

    @staticmethod
    def _normalize_prediction_tensor(output):
        if output.ndim == 4:
            batch_size, channels, height, width = output.shape
            return output.view(batch_size, channels, -1).permute(0, 2, 1)
        if output.ndim == 3 and output.shape[1] > output.shape[2]:
            return output.permute(0, 2, 1)
        return output

    def _parse_output_level(self, output, head_meta, treat_as_decoded=False):
        if not isinstance(output, torch.Tensor) or output.ndim not in {3, 4}:
            raise RuntimeError(f"Unsupported response distillation output type: {type(output)}")

        output = self._normalize_prediction_tensor(output)
        if output.ndim != 3:
            raise RuntimeError(f"Unsupported response distillation tensor rank: {output.ndim}")

        nc = head_meta["nc"]
        reg_max = head_meta["reg_max"]
        raw_dim = reg_max * 4 + nc
        decoded_dim = 4 + nc
        level_dim = output.shape[-1]

        if not treat_as_decoded and level_dim == raw_dim:
            return {"cls": output[..., reg_max * 4 :], "dfl": output[..., : reg_max * 4], "box": None}
        if level_dim == decoded_dim:
            return {"cls": output[..., 4:], "dfl": None, "box": output[..., :4]}
        if level_dim == raw_dim + 4:
            return {
                "cls": output[..., 4 + reg_max * 4 :],
                "dfl": output[..., 4 : 4 + reg_max * 4],
                "box": output[..., :4],
            }
        raise RuntimeError(
            "Unsupported response distillation output layout: "
            f"last_dim={level_dim}, expected one of {raw_dim}, {decoded_dim}, {raw_dim + 4}."
        )

    def _parse_model_outputs(self, outputs, model):
        head_meta = self._get_head_metadata(model)
        if isinstance(outputs, dict):
            raise RuntimeError("Response distillation does not support dict-style head outputs in this trainer.")
        if isinstance(outputs, tuple) and len(outputs) == 2 and isinstance(outputs[1], (list, tuple)):
            outputs = outputs[1]

        levels = []
        if isinstance(outputs, (list, tuple)):
            for output in outputs:
                levels.append(self._parse_output_level(output, head_meta, treat_as_decoded=False))
        elif isinstance(outputs, torch.Tensor):
            levels.append(self._parse_output_level(outputs, head_meta, treat_as_decoded=True))
        else:
            raise RuntimeError(f"Unsupported response distillation output container: {type(outputs)}")

        return {"levels": levels}

    def _init_distill_criterion(self):
        student_model = unwrap_model(self.model)
        teacher_model = unwrap_model(self.teacher_model)
        student_channels = self._get_feature_channels(student_model, self.student_feature_indices)
        teacher_channels = self._get_feature_channels(teacher_model, self.teacher_feature_indices)

        LOGGER.info(
            f"{colorstr('Distill config:')} student_channels={student_channels}, "
            f"teacher_channels={teacher_channels}"
        )

        self.feature_distill_module = FeatureDistillationModule(
            student_channels=student_channels,
            teacher_channels=teacher_channels,
            use_attention=self.use_attention,
        ).to(self.device)
        student_model.distill_feature_module = self.feature_distill_module
        self.distill_criterion = CombinedDistillationLoss(
            student_channels=student_channels,
            teacher_channels=teacher_channels,
            temperature=self.distill_temperature,
            alpha_feature=self.alpha_feature,
            alpha_response=self.alpha_response if self.response_distill_enabled else 0.0,
            alpha_relation=self.alpha_relation,
            use_attention=self.use_attention,
        )

        LOGGER.info(
            f"{colorstr('Distill loss:')} temperature={self.distill_temperature}, "
            f"alpha_feature={self.alpha_feature}, "
            f"alpha_response={self.alpha_response if self.response_distill_enabled else 0.0}, "
            f"alpha_relation={self.alpha_relation}, alpha_hard={self.alpha_hard}"
        )

    def _setup_train(self):
        ckpt = self.setup_model()
        self.model = self.model.to(self.device)
        self.set_model_attributes()

        self.model = attempt_compile(self.model, device=self.device, mode=self.args.compile)

        freeze_list = (
            self.args.freeze
            if isinstance(self.args.freeze, list)
            else range(self.args.freeze)
            if isinstance(self.args.freeze, int)
            else []
        )
        always_freeze_names = [".dfl"]
        freeze_layer_names = [f"model.{x}." for x in freeze_list] + always_freeze_names
        self.freeze_layer_names = freeze_layer_names
        for key, value in self.model.named_parameters():
            if any(name in key for name in freeze_layer_names):
                LOGGER.info(f"Freezing layer '{key}'")
                value.requires_grad = False
            elif not value.requires_grad and value.dtype.is_floating_point:
                LOGGER.warning(
                    f"setting 'requires_grad=True' for frozen layer '{key}'. "
                    "See ultralytics.engine.trainer for customization of frozen layers."
                )
                value.requires_grad = True

        self.amp = torch.tensor(self.args.amp).to(self.device)
        if self.amp and RANK in {-1, 0}:
            callbacks_backup = callbacks.default_callbacks.copy()
            self.amp = torch.tensor(check_amp(self.model), device=self.device)
            callbacks.default_callbacks = callbacks_backup
        if RANK > -1 and self.world_size > 1:
            dist.broadcast(self.amp.int(), src=0)
        self.amp = bool(self.amp)
        self.scaler = (
            torch.amp.GradScaler("cuda", enabled=self.amp) if TORCH_2_4 else torch.cuda.amp.GradScaler(enabled=self.amp)
        )

        gs = max(int(self.model.stride.max() if hasattr(self.model, "stride") else 32), 32)
        self.args.imgsz = check_imgsz(self.args.imgsz, stride=gs, floor=gs, max_dim=1)
        self.stride = gs

        if self.batch_size < 1 and RANK == -1:
            self.args.batch = self.batch_size = self.auto_batch()

        batch_size = self.batch_size // max(self.world_size, 1)
        self.train_loader = self.get_dataloader(
            self.data["train"], batch_size=batch_size, rank=LOCAL_RANK, mode="train"
        )
        if RANK in {-1, 0}:
            self.test_loader = self.get_dataloader(
                self.data.get("val") or self.data.get("test"),
                batch_size=batch_size if self.args.task == "obb" else batch_size * 2,
                rank=-1,
                mode="val",
            )
            self.validator = self.get_validator()
            metric_keys = self.validator.metrics.keys + self.label_loss_items(prefix="val")
            self.metrics = dict(zip(metric_keys, [0] * len(metric_keys)))

        self._load_teacher_model()
        self._setup_feature_hooks()
        self._configure_response_distillation()
        self._init_distill_criterion()

        if self.world_size > 1:
            self.model = nn.parallel.DistributedDataParallel(self.model, device_ids=[RANK], find_unused_parameters=True)

        if RANK in {-1, 0}:
            self.ema = ModelEMA(self.model)
            if self.args.plots:
                self.plot_training_labels()

        self.accumulate = max(round(self.args.nbs / self.batch_size), 1)
        weight_decay = self.args.weight_decay * self.batch_size * self.accumulate / self.args.nbs
        iterations = math.ceil(len(self.train_loader.dataset) / max(self.batch_size, self.args.nbs)) * self.epochs
        self.optimizer = self.build_optimizer(
            model=self.model,
            name=self.args.optimizer,
            lr=self.args.lr0,
            momentum=self.args.momentum,
            decay=weight_decay,
            iterations=iterations,
        )
        self._setup_scheduler()
        self.stopper, self.stop = EarlyStopping(patience=self.args.patience), False
        self.resume_training(ckpt)
        self.scheduler.last_epoch = self.start_epoch - 1
        self.run_callbacks("on_pretrain_routine_end")

    def _broadcast_stop_signal(self, stop):
        if RANK != -1 and self.world_size > 1:
            broadcast_list = [stop if RANK == 0 else None]
            dist.broadcast_object_list(broadcast_list, 0)
            return bool(broadcast_list[0])
        return bool(stop)

    def _do_train(self):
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
            f"Image sizes {self.args.imgsz} train, {self.args.imgsz} val\n"
            f"Using {self.train_loader.num_workers * (self.world_size or 1)} dataloader workers\n"
            f"Logging results to {colorstr('bold', self.save_dir)}\n"
            f"Starting training for " + (f"{self.args.time} hours..." if self.args.time else f"{self.epochs} epochs...")
        )

        if self.args.close_mosaic:
            base_idx = (self.epochs - self.args.close_mosaic) * nb
            self.plot_idx.extend([base_idx, base_idx + 1, base_idx + 2])

        epoch = self.start_epoch
        self.optimizer.zero_grad()

        try:
            while True:
                self.epoch = epoch
                self.run_callbacks("on_train_epoch_start")

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    self.scheduler.step()

                self._model_train()
                if RANK != -1:
                    self.train_loader.sampler.set_epoch(epoch)

                if epoch == (self.epochs - self.args.close_mosaic):
                    self._close_dataloader_mosaic()
                    self.train_loader.reset()

                pbar = enumerate(self.train_loader)
                if RANK in {-1, 0}:
                    LOGGER.info(self.progress_string())
                    pbar = TQDM(enumerate(self.train_loader), total=nb)

                self.tloss = None
                epoch_distill_sums = {}
                epoch_distill_steps = 0

                for i, batch in pbar:
                    self.run_callbacks("on_train_batch_start")
                    ni = i + nb * epoch

                    if ni <= nw:
                        xi = [0, nw]
                        self.accumulate = max(1, int(np.interp(ni, xi, [1, self.args.nbs / self.batch_size]).round()))
                        for j, x in enumerate(self.optimizer.param_groups):
                            x["lr"] = np.interp(
                                ni,
                                xi,
                                [self.args.warmup_bias_lr if j == 0 else 0.0, x["initial_lr"] * self.lf(epoch)],
                            )
                            if "momentum" in x:
                                x["momentum"] = np.interp(ni, xi, [self.args.warmup_momentum, self.args.momentum])

                    with autocast(self.amp):
                        batch = self.preprocess_batch(batch)
                        txt_feats = self._resolve_txt_feats(batch)
                        batch["txt_feats"] = txt_feats

                        self.student_feature_outputs.clear()
                        student_preds = self.model(batch["img"], txt_feats=txt_feats)
                        student_features = self._gather_hook_features(
                            self.student_feature_outputs, self.student_feature_indices
                        )
                        hard_loss, hard_loss_items = unwrap_model(self.model).loss(batch, student_preds)
                        hard_loss = hard_loss.sum() * self.alpha_hard

                        with torch.no_grad():
                            self.teacher_feature_outputs.clear()
                            teacher_preds = self.teacher_model(batch["img"], txt_feats=txt_feats)
                            teacher_features = self._gather_hook_features(
                                self.teacher_feature_outputs, self.teacher_feature_indices
                            )

                        student_data = {
                            "features": student_features,
                            "outputs": self._parse_model_outputs(student_preds, self.model),
                        }
                        teacher_data = {
                            "features": teacher_features,
                            "outputs": self._parse_model_outputs(teacher_preds, self.teacher_model),
                        }
                        distill_losses = self.distill_criterion(
                            student_data,
                            teacher_data,
                            feature_distill_module=unwrap_model(self.model).distill_feature_module,
                        )

                        if self.progressive_distill:
                            progress = epoch / max(self.epochs, 1)
                            distill_weight = 1.0 - 0.3 * progress
                        else:
                            distill_weight = 1.0

                        total_distill_loss = distill_losses["total_distill"] * distill_weight
                        self.loss = hard_loss + total_distill_loss
                        if RANK != -1:
                            self.loss *= self.world_size

                        for key, value in distill_losses.items():
                            epoch_distill_sums[key] = epoch_distill_sums.get(key, 0.0) + float(value.detach().item())
                        epoch_distill_steps += 1

                        self.loss_items = torch.cat(
                            [hard_loss_items, total_distill_loss.detach().unsqueeze(0).to(self.device)]
                        )
                        self.tloss = self.loss_items if self.tloss is None else (self.tloss * i + self.loss_items) / (i + 1)

                    self.scaler.scale(self.loss).backward()

                    if ni - last_opt_step >= self.accumulate:
                        self.optimizer_step()
                        last_opt_step = ni

                        if self.args.time:
                            self.stop = self._broadcast_stop_signal(
                                (time.time() - self.train_time_start) > (self.args.time * 3600)
                            )
                            if self.stop:
                                break

                    if RANK in {-1, 0}:
                        self.run_callbacks("on_batch_end")
                        if self.args.plots and ni in self.plot_idx:
                            self.plot_training_samples(batch, ni)

                    self.run_callbacks("on_train_batch_end")

                self.latest_distill_metrics = (
                    {key: value / epoch_distill_steps for key, value in epoch_distill_sums.items()}
                    if epoch_distill_steps
                    else {}
                )
                self.lr = {f"lr/pg{ir}": x["lr"] for ir, x in enumerate(self.optimizer.param_groups)}
                self.run_callbacks("on_train_epoch_end")

                final_epoch = epoch + 1 >= self.epochs
                if RANK in {-1, 0}:
                    self.ema.update_attr(self.model, include=["yaml", "nc", "args", "names", "stride", "class_weights"])
                    if self.args.val or final_epoch or self.stopper.possible_stop or self.stop:
                        self._clear_memory(threshold=0.5)
                        self.metrics, self.fitness = self.validate()

                if self._handle_nan_recovery(epoch):
                    continue

                self.nan_recovery_attempts = 0
                if RANK in {-1, 0}:
                    self._record_epoch_losses(epoch)
                    if self.args.plots and ((epoch + 1) % self.loss_plot_interval == 0 or final_epoch):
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
                if self.args.time and RANK in {-1, 0}:
                    mean_epoch_time = (t - self.train_time_start) / (epoch - self.start_epoch + 1)
                    self.epochs = self.args.epochs = math.ceil(self.args.time * 3600 / mean_epoch_time)
                    self._setup_scheduler()
                    self.scheduler.last_epoch = self.epoch
                    self.stop |= epoch >= self.epochs
                self.run_callbacks("on_fit_epoch_end")
                self._clear_memory(0.5)

                self.stop = self._broadcast_stop_signal(self.stop)
                if self.stop:
                    break
                epoch += 1
        finally:
            self._remove_feature_hooks()

        if RANK in {-1, 0}:
            seconds = time.time() - self.train_time_start
            LOGGER.info(f"\n{epoch - self.start_epoch + 1} epochs completed in {seconds / 3600:.3f} hours.")
            self.final_eval()
            if self.args.plots:
                self.plot_metrics()
            self.run_callbacks("on_train_end")

        self._clear_memory()
        from ultralytics.utils.torch_utils import unset_deterministic

        unset_deterministic()
        self.run_callbacks("teardown")

    def validate(self):
        original_loss_items = None
        original_tloss = None

        if hasattr(self, "loss_items") and self.loss_items is not None and len(self.loss_items) > len(self.loss_names):
            original_loss_items = self.loss_items.clone()
            self.loss_items = self.loss_items[: len(self.loss_names)]

        if hasattr(self, "tloss") and self.tloss is not None and len(self.tloss) > len(self.loss_names):
            original_tloss = self.tloss.clone()
            self.tloss = self.tloss[: len(self.loss_names)]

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

        if loss_items is None:
            return keys

        if len(loss_items) > len(keys):
            loss_items = loss_items[: len(keys)]
        elif len(loss_items) < len(keys):
            loss_items = list(loss_items) + [0.0] * (len(keys) - len(loss_items))
        loss_items = [round(float(x), 5) for x in loss_items]
        return dict(zip(keys, loss_items))

    def _record_epoch_losses(self, epoch):
        self.loss_history["epoch"].append(epoch)
        if hasattr(self, "tloss") and self.tloss is not None:
            tloss = self.tloss.detach().cpu().numpy() if isinstance(self.tloss, torch.Tensor) else self.tloss
            if len(tloss) >= 3:
                self.loss_history["train_box_loss"].append(float(tloss[0]))
                self.loss_history["train_cls_loss"].append(float(tloss[1]))
                self.loss_history["train_dfl_loss"].append(float(tloss[2]))
                self.loss_history["train_loss"].append(float(tloss[0] + tloss[1] + tloss[2]))
                self.loss_history["train_distill_loss"].append(float(tloss[3]) if len(tloss) >= 4 else 0.0)
            else:
                self.loss_history["train_loss"].append(0.0)
                self.loss_history["train_distill_loss"].append(0.0)

        if hasattr(self, "metrics") and self.metrics is not None:
            val_box = self.metrics.get("val/box_loss", 0.0)
            val_cls = self.metrics.get("val/cls_loss", 0.0)
            val_dfl = self.metrics.get("val/dfl_loss", 0.0)
            self.loss_history["val_box_loss"].append(float(val_box))
            self.loss_history["val_cls_loss"].append(float(val_cls))
            self.loss_history["val_dfl_loss"].append(float(val_dfl))
            self.loss_history["val_loss"].append(float(val_box + val_cls + val_dfl))

        if len(self.loss_history["train_loss"]) >= self.smooth_window:
            smooth_train = np.mean(self.loss_history["train_loss"][-self.smooth_window :])
            self.loss_history["smooth_train_loss"].append(float(smooth_train))
        else:
            self.loss_history["smooth_train_loss"].append(0.0)

        if len(self.loss_history["val_loss"]) >= self.smooth_window:
            smooth_val = np.mean(self.loss_history["val_loss"][-self.smooth_window :])
            self.loss_history["smooth_val_loss"].append(float(smooth_val))
        else:
            self.loss_history["smooth_val_loss"].append(0.0)

        distill_parts = ", ".join(
            f"{key}={value:.4f}" for key, value in self.latest_distill_metrics.items() if key != "total_distill"
        )
        LOGGER.info(
            f"Epoch {epoch} | Train Distill: {self.loss_history['train_distill_loss'][-1]:.4f} | "
            f"{distill_parts if distill_parts else 'no component metrics'} | "
            f"Smooth T/V: {self.loss_history['smooth_train_loss'][-1]:.4f}/"
            f"{self.loss_history['smooth_val_loss'][-1]:.4f}"
        )

    def _plot_loss_curves(self):
        try:
            if plt is None:
                return
            plt.switch_backend("Agg")
            epochs = self.loss_history["epoch"]
            if not epochs:
                return

            save_dir = Path(self.save_dir) / "loss_curves"
            save_dir.mkdir(parents=True, exist_ok=True)

            fig, axes = plt.subplots(2, 2, figsize=(16, 12))

            ax1 = axes[0, 0]
            ax1.plot(epochs, self.loss_history["train_loss"], label="Train")
            ax1.plot(epochs[: len(self.loss_history["val_loss"])], self.loss_history["val_loss"], label="Val")
            ax1.set_title("Total Loss")
            ax1.legend()

            ax2 = axes[0, 1]
            ax2.plot(epochs, self.loss_history["train_distill_loss"], "m-", label="Distill")
            ax2.set_title("Distillation Loss")
            ax2.legend()

            ax3 = axes[1, 0]
            ax3.plot(epochs, self.loss_history["train_box_loss"], label="Box")
            ax3.plot(epochs, self.loss_history["train_cls_loss"], label="Cls")
            ax3.plot(epochs, self.loss_history["train_dfl_loss"], label="DFL")
            ax3.set_title("Loss Components")
            ax3.legend()

            ax4 = axes[1, 1]
            ax4.plot(epochs, self.loss_history["smooth_train_loss"], label="Smooth Train")
            ax4.plot(epochs, self.loss_history["smooth_val_loss"], label="Smooth Val")
            ax4.set_title("Smoothed Loss")
            ax4.legend()

            plt.tight_layout()
            plt.savefig(save_dir / "loss_curves_realtime.png")
            plt.close(fig)
        except Exception as exc:
            LOGGER.warning(f"Failed to plot loss curves: {exc}")
