"""
Knowledge distillation loss functions for image-only YOLO-World training.
"""

import torch
import torch.nn.functional as F
from torch import nn

from ultralytics.utils import LOGGER


class FeatureDistillationModule(nn.Module):
    """Trainable feature alignment module owned by the student model."""

    def __init__(self, student_channels, teacher_channels, use_attention=True):
        super().__init__()
        self.use_attention = use_attention
        self.align_modules = nn.ModuleList(
            [
                nn.Sequential(nn.Conv2d(s_ch, t_ch, kernel_size=1, bias=False), nn.BatchNorm2d(t_ch))
                for s_ch, t_ch in zip(student_channels, teacher_channels)
            ]
        )

        if use_attention:
            self.attention_modules = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Conv2d(t_ch, max(t_ch // 8, 1), kernel_size=1),
                        nn.ReLU(inplace=True),
                        nn.Conv2d(max(t_ch // 8, 1), t_ch, kernel_size=1),
                        nn.Sigmoid(),
                    )
                    for t_ch in teacher_channels
                ]
            )
        else:
            self.attention_modules = nn.ModuleList()

    def _zero(self):
        param = next(self.parameters(), None)
        device = param.device if param is not None else "cpu"
        return torch.tensor(0.0, device=device)

    def forward(self, student_features, teacher_features):
        if len(student_features) != len(teacher_features):
            raise ValueError(
                "Student/teacher feature levels differ: "
                f"{len(student_features)} vs {len(teacher_features)}."
            )

        if not student_features:
            return self._zero()

        if len(self.align_modules) < len(student_features):
            raise RuntimeError(
                "Feature alignment module count does not match available features: "
                f"{len(self.align_modules)} vs {len(student_features)}."
            )

        loss = self._zero()
        for i, (s_feat, t_feat) in enumerate(zip(student_features, teacher_features)):
            s_feat_aligned = self.align_modules[i](s_feat)
            if s_feat_aligned.shape[-2:] != t_feat.shape[-2:]:
                s_feat_aligned = F.interpolate(
                    s_feat_aligned, size=t_feat.shape[-2:], mode="bilinear", align_corners=False
                )

            if self.use_attention and i < len(self.attention_modules):
                attention_map = self.attention_modules[i](t_feat)
                t_feat = t_feat * attention_map
                s_feat_aligned = s_feat_aligned * attention_map

            loss = loss + F.mse_loss(
                F.normalize(s_feat_aligned.flatten(2), dim=2),
                F.normalize(t_feat.flatten(2), dim=2),
            )

        return loss / len(student_features)


class ResponseDistillationLoss(nn.Module):
    """Distill detection head outputs from compatible student/teacher heads."""

    def __init__(self, temperature=3.0, alpha_cls=1.0, alpha_box=1.0, alpha_dfl=1.0):
        super().__init__()
        self.temperature = temperature
        self.alpha_cls = alpha_cls
        self.alpha_box = alpha_box
        self.alpha_dfl = alpha_dfl
        self._warned_messages = set()

    @staticmethod
    def _zero_like(reference):
        device = reference.device if isinstance(reference, torch.Tensor) else "cpu"
        return torch.tensor(0.0, device=device)

    def _warn_once(self, message):
        if message not in self._warned_messages:
            LOGGER.warning(message)
            self._warned_messages.add(message)

    def _empty_losses(self, reference):
        return {
            "cls_distill": self._zero_like(reference),
            "dfl_distill": self._zero_like(reference),
        }

    def _level_kl(self, student, teacher):
        return F.kl_div(
            F.log_softmax(student / self.temperature, dim=-1),
            F.softmax(teacher / self.temperature, dim=-1),
            reduction="batchmean",
        ) * (self.temperature**2)

    def forward(self, student_outputs, teacher_outputs):
        student_levels = student_outputs.get("levels", [])
        teacher_levels = teacher_outputs.get("levels", [])
        if len(student_levels) != len(teacher_levels):
            raise RuntimeError(
                "Response distillation requires matching feature levels, got "
                f"{len(student_levels)} vs {len(teacher_levels)}."
            )

        if not student_levels:
            return {}

        cls_losses = []
        dfl_losses = []
        box_losses = []

        for idx, (student_level, teacher_level) in enumerate(zip(student_levels, teacher_levels)):
            student_cls = student_level.get("cls")
            teacher_cls = teacher_level.get("cls")
            if student_cls is None or teacher_cls is None:
                raise RuntimeError(f"Missing cls logits for response distillation at level {idx}.")
            if student_cls.shape != teacher_cls.shape:
                raise RuntimeError(
                    f"Response distillation class logits mismatch at level {idx}: "
                    f"{tuple(student_cls.shape)} vs {tuple(teacher_cls.shape)}."
                )
            if self.alpha_cls > 0 and student_cls.numel() > 0:
                cls_losses.append(self._level_kl(student_cls, teacher_cls) * self.alpha_cls)

            student_dfl = student_level.get("dfl")
            teacher_dfl = teacher_level.get("dfl")
            if student_dfl is not None and teacher_dfl is not None:
                if student_dfl.shape != teacher_dfl.shape:
                    raise RuntimeError(
                        f"Response distillation DFL mismatch at level {idx}: "
                        f"{tuple(student_dfl.shape)} vs {tuple(teacher_dfl.shape)}."
                    )
                if self.alpha_dfl > 0 and student_dfl.numel() > 0:
                    dfl_losses.append(self._level_kl(student_dfl, teacher_dfl) * self.alpha_dfl)
            elif student_dfl is not None or teacher_dfl is not None:
                self._warn_once(f"Skipping DFL response distillation at level {idx}: only one side provides DFL logits.")

            student_box = student_level.get("box")
            teacher_box = teacher_level.get("box")
            if student_box is not None and teacher_box is not None:
                if student_box.shape != teacher_box.shape:
                    raise RuntimeError(
                        f"Response distillation box mismatch at level {idx}: "
                        f"{tuple(student_box.shape)} vs {tuple(teacher_box.shape)}."
                    )
                if self.alpha_box > 0 and student_box.numel() > 0:
                    box_losses.append(F.smooth_l1_loss(student_box, teacher_box, reduction="mean") * self.alpha_box)
            elif student_box is not None or teacher_box is not None:
                self._warn_once(f"Skipping box response distillation at level {idx}: only one side provides boxes.")

        reference = student_levels[0].get("cls")
        losses = self._empty_losses(reference)
        if cls_losses:
            losses["cls_distill"] = torch.stack(cls_losses).mean()
        if dfl_losses:
            losses["dfl_distill"] = torch.stack(dfl_losses).mean()
        if box_losses:
            losses["box_distill"] = torch.stack(box_losses).mean()
        return losses


class RelationDistillationLoss(nn.Module):
    """Lightweight relation distillation on pooled feature maps."""

    def __init__(self, max_resolution=20):
        super().__init__()
        self.max_resolution = max_resolution

    def _pool_feature(self, feature):
        h, w = feature.shape[-2:]
        target_size = (min(h, self.max_resolution), min(w, self.max_resolution))
        if target_size != (h, w):
            feature = F.adaptive_avg_pool2d(feature, target_size)
        return feature

    def compute_similarity(self, feature):
        feature = self._pool_feature(feature)
        batch, channels, _, _ = feature.shape
        feature = feature.view(batch, channels, -1)
        feature = F.normalize(feature, p=2, dim=1)
        return torch.bmm(feature.transpose(1, 2), feature)

    def forward(self, student_features, teacher_features):
        min_len = min(len(student_features), len(teacher_features))
        if min_len == 0:
            device = student_features[0].device if student_features else "cpu"
            return torch.tensor(0.0, device=device)

        loss = torch.tensor(0.0, device=student_features[0].device)
        for s_feat, t_feat in zip(student_features[:min_len], teacher_features[:min_len]):
            if s_feat.shape[-2:] != t_feat.shape[-2:]:
                s_feat = F.interpolate(s_feat, size=t_feat.shape[-2:], mode="bilinear", align_corners=False)
            loss = loss + F.mse_loss(self.compute_similarity(s_feat), self.compute_similarity(t_feat))
        return loss / min_len


class CombinedDistillationLoss(nn.Module):
    """Combine feature, response, and relation distillation losses."""

    def __init__(
        self,
        student_channels,
        teacher_channels,
        temperature=3.0,
        alpha_feature=2.0,
        alpha_response=1.0,
        alpha_relation=0.0,
        use_attention=True,
        relation_pool_size=20,
    ):
        super().__init__()
        self.alpha_feature = alpha_feature
        self.alpha_response = alpha_response
        self.alpha_relation = alpha_relation

        self.student_channels = student_channels
        self.teacher_channels = teacher_channels
        self.use_attention = use_attention
        self.response_distill = (
            ResponseDistillationLoss(temperature=temperature) if alpha_response > 0 else None
        )
        self.relation_distill = (
            RelationDistillationLoss(max_resolution=relation_pool_size) if alpha_relation > 0 else None
        )

    def forward(self, student_data, teacher_data, feature_distill_module=None):
        feature_reference = student_data["features"][0] if student_data["features"] else None
        output_levels = student_data.get("outputs", {}).get("levels", [])
        output_reference = output_levels[0].get("cls") if output_levels else None
        reference = feature_reference if feature_reference is not None else output_reference
        device = reference.device if isinstance(reference, torch.Tensor) else "cpu"
        losses = {
            "feature_distill": torch.tensor(0.0, device=device),
            "cls_distill": torch.tensor(0.0, device=device),
            "dfl_distill": torch.tensor(0.0, device=device),
        }
        total_distill_loss = torch.tensor(0.0, device=device)

        if self.alpha_feature > 0:
            if feature_distill_module is None:
                raise RuntimeError("Feature distillation is enabled but no feature alignment module was provided.")
            losses["feature_distill"] = (
                feature_distill_module(student_data["features"], teacher_data["features"]) * self.alpha_feature
            )
            total_distill_loss = total_distill_loss + losses["feature_distill"]

        if self.response_distill is not None:
            response_losses = self.response_distill(student_data["outputs"], teacher_data["outputs"])
            losses["cls_distill"] = response_losses.get("cls_distill", losses["cls_distill"])
            losses["dfl_distill"] = response_losses.get("dfl_distill", losses["dfl_distill"])
            total_distill_loss = total_distill_loss + losses["cls_distill"] + losses["dfl_distill"]
            if "box_distill" in response_losses:
                losses["box_distill"] = response_losses["box_distill"]
                total_distill_loss = total_distill_loss + losses["box_distill"]

        if self.relation_distill is not None:
            losses["relation_distill"] = self.relation_distill(student_data["features"], teacher_data["features"]) * self.alpha_relation
            total_distill_loss = total_distill_loss + losses["relation_distill"]

        losses["total_distill"] = total_distill_loss
        return losses
