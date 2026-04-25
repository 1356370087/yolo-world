"""Distillation loss definitions for text-image YOLO-World training."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.utils import LOGGER


class AttentionDistillationLoss(nn.Module):
    """Distill spatial attention maps between student and teacher features."""

    def forward(self, student_features, teacher_features):
        loss = 0.0
        num_feats = len(student_features)
        for s_feat, t_feat in zip(student_features, teacher_features):
            if s_feat.shape[-2:] != t_feat.shape[-2:]:
                s_feat = F.interpolate(s_feat, size=t_feat.shape[-2:], mode="bilinear", align_corners=False)

            s_att = torch.mean(torch.pow(s_feat, 2), dim=1)
            t_att = torch.mean(torch.pow(t_feat, 2), dim=1)
            s_att_norm = F.normalize(s_att.view(s_att.size(0), -1), p=2, dim=1)
            t_att_norm = F.normalize(t_att.view(t_att.size(0), -1), p=2, dim=1)
            loss += F.mse_loss(s_att_norm, t_att_norm)

        return loss / max(num_feats, 1)


class FeatureDistillationLoss(nn.Module):
    """Align intermediate student and teacher features."""

    def __init__(self, student_channels, teacher_channels, use_attention=True):
        super().__init__()
        self.use_attention = use_attention
        self.align_modules = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(s_ch, t_ch, kernel_size=1, bias=False),
                    nn.BatchNorm2d(t_ch),
                )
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

    def forward(self, student_features, teacher_features):
        if len(student_features) != len(teacher_features):
            min_len = min(len(student_features), len(teacher_features))
            student_features = student_features[:min_len]
            teacher_features = teacher_features[:min_len]

        if not student_features:
            device = self.align_modules[0][0].weight.device if self.align_modules else "cpu"
            return torch.tensor(0.0, device=device)

        loss = 0.0
        num_features = len(student_features)

        for i, (s_feat, t_feat) in enumerate(zip(student_features, teacher_features)):
            s_feat_aligned = self.align_modules[i](s_feat)
            if s_feat_aligned.shape[-2:] != t_feat.shape[-2:]:
                s_feat_aligned = F.interpolate(
                    s_feat_aligned,
                    size=t_feat.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )

            if self.use_attention and i < len(self.attention_modules):
                attention_map = self.attention_modules[i](t_feat)
                t_feat = t_feat * attention_map
                s_feat_aligned = s_feat_aligned * attention_map

            loss += F.mse_loss(
                F.normalize(s_feat_aligned.flatten(2), dim=2),
                F.normalize(t_feat.flatten(2), dim=2),
            )

        return loss / max(num_features, 1)


class ResponseDistillationLoss(nn.Module):
    """Distill comparable detection head responses without fabricating decoded boxes."""

    def __init__(self, temperature=4.0, alpha_cls=1.0, alpha_box=1.0, alpha_dfl=1.0, teacher_conf_thres=None):
        super().__init__()
        self.temperature = temperature
        self.alpha_cls = alpha_cls
        self.alpha_box = alpha_box
        self.alpha_dfl = alpha_dfl
        self.teacher_conf_thres = teacher_conf_thres
        self._warned_messages = set()

    def _warn_once(self, message):
        if message not in self._warned_messages:
            LOGGER.warning(message)
            self._warned_messages.add(message)

    def _build_conf_mask(self, teacher_cls):
        if self.teacher_conf_thres is None:
            return None
        conf = F.softmax(teacher_cls, dim=-1).amax(dim=-1)
        return conf > self.teacher_conf_thres

    @staticmethod
    def _masked_mean(values, mask):
        if mask is None:
            return values.mean()
        if mask.sum() == 0:
            return values.new_zeros(())
        return values[mask].mean()

    def _level_kl(self, student, teacher, mask):
        values = F.kl_div(
            F.log_softmax(student / self.temperature, dim=-1),
            F.softmax(teacher / self.temperature, dim=-1),
            reduction="none",
        ).sum(dim=-1) * (self.temperature**2)
        return self._masked_mean(values, mask)

    def _validate_cls_level(self, level_idx, student_cls, teacher_cls):
        if student_cls.shape[:2] != teacher_cls.shape[:2]:
            self._warn_once(
                f"Skipping response distillation: level {level_idx} anchor layout differs "
                f"({tuple(student_cls.shape)} vs {tuple(teacher_cls.shape)})."
            )
            return False
        if student_cls.shape[-1] != teacher_cls.shape[-1]:
            raise ValueError(
                f"Incompatible class dimension at level {level_idx}: "
                f"{student_cls.shape[-1]} vs {teacher_cls.shape[-1]}"
            )
        return True

    def forward(self, student_outputs, teacher_outputs, gt_classes=None):
        del gt_classes  # unused; class truncation/masking is intentionally disabled

        student_levels = student_outputs.get("levels", [])
        teacher_levels = teacher_outputs.get("levels", [])
        if len(student_levels) != len(teacher_levels):
            self._warn_once(
                f"Skipping response distillation: student/teacher level counts differ "
                f"({len(student_levels)} vs {len(teacher_levels)})."
            )
            return {}

        cls_losses = []
        dfl_losses = []
        box_losses = []

        for idx, (student_level, teacher_level) in enumerate(zip(student_levels, teacher_levels)):
            student_cls = student_level.get("cls")
            teacher_cls = teacher_level.get("cls")
            if student_cls is None or teacher_cls is None:
                self._warn_once(f"Skipping response distillation: missing cls logits at level {idx}.")
                return {}
            if not self._validate_cls_level(idx, student_cls, teacher_cls):
                return {}

            conf_mask = self._build_conf_mask(teacher_cls)
            cls_losses.append(self._level_kl(student_cls, teacher_cls, conf_mask))

            student_dfl = student_level.get("dfl")
            teacher_dfl = teacher_level.get("dfl")
            if student_dfl is not None and teacher_dfl is not None:
                if student_dfl.shape != teacher_dfl.shape:
                    self._warn_once(
                        f"Skipping response distillation: level {idx} DFL shape differs "
                        f"({tuple(student_dfl.shape)} vs {tuple(teacher_dfl.shape)})."
                    )
                    return {}
                dfl_losses.append(self._level_kl(student_dfl, teacher_dfl, conf_mask))
            elif student_dfl is not None or teacher_dfl is not None:
                self._warn_once(f"Skipping DFL distillation at level {idx}: only one side provides DFL logits.")

            student_box = student_level.get("box")
            teacher_box = teacher_level.get("box")
            if student_box is not None and teacher_box is not None:
                if student_box.shape != teacher_box.shape:
                    self._warn_once(
                        f"Skipping response distillation: level {idx} box shape differs "
                        f"({tuple(student_box.shape)} vs {tuple(teacher_box.shape)})."
                    )
                    return {}
                box_delta = F.smooth_l1_loss(student_box, teacher_box, reduction="none").mean(dim=-1)
                box_losses.append(self._masked_mean(box_delta, conf_mask))

        losses = {}
        if cls_losses:
            losses["cls_distill"] = torch.stack(cls_losses).mean() * self.alpha_cls
        if dfl_losses:
            losses["dfl_distill"] = torch.stack(dfl_losses).mean() * self.alpha_dfl
        if box_losses:
            losses["box_distill"] = torch.stack(box_losses).mean() * self.alpha_box
        return losses


class RelationDistillationLoss(nn.Module):
    """Distill pairwise relations between feature maps."""

    @staticmethod
    def compute_similarity(feature):
        batch, channels, height, width = feature.shape
        feature = feature.view(batch, channels, -1)
        feature = F.normalize(feature, p=2, dim=1)
        return torch.bmm(feature.transpose(1, 2), feature)

    def forward(self, student_features, teacher_features):
        if len(student_features) != len(teacher_features):
            min_len = min(len(student_features), len(teacher_features))
            student_features = student_features[:min_len]
            teacher_features = teacher_features[:min_len]

        if not student_features:
            return torch.tensor(0.0, device="cuda" if torch.cuda.is_available() else "cpu")

        loss = 0.0
        num_features = len(student_features)
        for s_feat, t_feat in zip(student_features, teacher_features):
            if s_feat.shape[-2:] != t_feat.shape[-2:]:
                s_feat = F.interpolate(s_feat, size=t_feat.shape[-2:], mode="bilinear", align_corners=False)
            loss += F.mse_loss(self.compute_similarity(s_feat), self.compute_similarity(t_feat))
        return loss / max(num_features, 1)


class CombinedDistillationLoss(nn.Module):
    """Aggregate feature, attention, response, and relation distillation losses."""

    def __init__(
        self,
        student_channels,
        teacher_channels,
        temperature=4.0,
        alpha_feature=1.0,
        alpha_response=1.0,
        alpha_attention=1.0,
        alpha_relation=0.0,
        teacher_conf_thres=None,
        use_attention=True,
    ):
        super().__init__()
        self.alpha_feature = alpha_feature
        self.alpha_response = alpha_response
        self.alpha_attention = alpha_attention
        self.alpha_relation = alpha_relation

        if alpha_feature > 0:
            self.feature_distill = FeatureDistillationLoss(student_channels, teacher_channels, use_attention=use_attention)
        if alpha_response > 0:
            self.response_distill = ResponseDistillationLoss(
                temperature=temperature,
                teacher_conf_thres=teacher_conf_thres,
            )
        if alpha_attention > 0:
            self.attention_distill = AttentionDistillationLoss()
        if alpha_relation > 0:
            self.relation_distill = RelationDistillationLoss()

    def forward(self, student_data, teacher_data, gt_classes=None):
        del gt_classes

        losses = {}
        total_distill_loss = 0.0

        if self.alpha_feature > 0:
            feature_loss = self.feature_distill(student_data["features"], teacher_data["features"]) * self.alpha_feature
            losses["feature_distill"] = feature_loss
            total_distill_loss += feature_loss

        if self.alpha_attention > 0:
            attention_loss = (
                self.attention_distill(student_data["features"], teacher_data["features"]) * self.alpha_attention
            )
            losses["attention_distill"] = attention_loss
            total_distill_loss += attention_loss

        if self.alpha_response > 0:
            response_losses = self.response_distill(student_data["outputs"], teacher_data["outputs"])
            for key, value in response_losses.items():
                losses[key] = value
                total_distill_loss += value

        if self.alpha_relation > 0:
            relation_loss = self.relation_distill(student_data["features"], teacher_data["features"]) * self.alpha_relation
            losses["relation_distill"] = relation_loss
            total_distill_loss += relation_loss

        losses["total_distill"] = total_distill_loss
        return losses
