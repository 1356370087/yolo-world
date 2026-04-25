from pathlib import Path

import pytest
import torch
import torch.nn as nn
import yaml

from distillation_text.distillation_loss_text import CombinedDistillationLoss, ResponseDistillationLoss
from distillation_text.distillation_trainer_text import DistillationTrainerText
from train_distillation_text import build_text_image_data_config, resolve_grounding_json


class DummyHead:
    nc = 3


class DummyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1))
        self.model = [DummyHead()]


def make_level(batch=2, anchors=4, classes=3, reg_max=16):
    return torch.randn(batch, reg_max * 4 + classes, 2, anchors // 2)


def make_outputs(levels=3, batch=2, anchors=(4, 8, 16), classes=3):
    return [torch.randn(batch, 64 + classes, 1, anchor) for anchor in anchors[:levels]]


def test_resolve_txt_feats_expands_batch_dimension():
    trainer = DistillationTrainerText.__new__(DistillationTrainerText)
    trainer.model = DummyModel()
    trainer.device = torch.device("cpu")
    trainer.class_txt_feats = None
    trainer._warned_missing_txt_feats = False
    trainer.data = {"nc": 3, "names": {0: "cat", 1: "dog", 2: "bird"}}
    trainer._build_class_txt_feats = lambda batch_size=None, dtype=None: torch.ones(1, 3, 512, dtype=dtype)

    batch = {"img": torch.randn(2, 3, 32, 32)}
    txt_feats = trainer._resolve_txt_feats(batch)

    assert txt_feats.shape == (2, 3, 512)


def test_parse_model_outputs_keeps_training_logits_and_skips_fake_boxes():
    trainer = DistillationTrainerText.__new__(DistillationTrainerText)
    trainer.device = torch.device("cpu")

    parsed = trainer._parse_model_outputs(make_outputs())

    assert len(parsed["levels"]) == 3
    assert all(level["cls"] is not None for level in parsed["levels"])
    assert all(level["dfl"] is not None for level in parsed["levels"])
    assert all(level["box"] is None for level in parsed["levels"])


def test_response_distill_skips_incompatible_anchor_layout_without_interpolation():
    criterion = ResponseDistillationLoss(teacher_conf_thres=0.25)
    student = {"levels": [{"cls": torch.randn(1, 8, 3), "dfl": torch.randn(1, 8, 64), "box": None}]}
    teacher = {"levels": [{"cls": torch.randn(1, 6, 3), "dfl": torch.randn(1, 6, 64), "box": None}]}

    losses = criterion(student, teacher)

    assert losses == {}


def test_response_distill_rejects_class_dimension_mismatch():
    criterion = ResponseDistillationLoss()
    student = {"levels": [{"cls": torch.randn(1, 8, 3), "dfl": torch.randn(1, 8, 64), "box": None}]}
    teacher = {"levels": [{"cls": torch.randn(1, 8, 4), "dfl": torch.randn(1, 8, 64), "box": None}]}

    with pytest.raises(ValueError, match="class dimension"):
        criterion(student, teacher)


def test_combined_distill_outputs_do_not_include_disabled_text_embedding_branch():
    criterion = CombinedDistillationLoss(
        student_channels=[16, 32, 64],
        teacher_channels=[16, 32, 64],
        alpha_feature=1.0,
        alpha_response=1.0,
        alpha_attention=1.0,
        alpha_relation=0.0,
    )
    student = {
        "features": [torch.randn(1, 16, 8, 8), torch.randn(1, 32, 4, 4), torch.randn(1, 64, 2, 2)],
        "outputs": {"levels": [{"cls": torch.randn(1, 8, 3), "dfl": torch.randn(1, 8, 64), "box": None}]},
    }
    teacher = {
        "features": [torch.randn(1, 16, 8, 8), torch.randn(1, 32, 4, 4), torch.randn(1, 64, 2, 2)],
        "outputs": {"levels": [{"cls": torch.randn(1, 8, 3), "dfl": torch.randn(1, 8, 64), "box": None}]},
    }

    losses = criterion(student, teacher)

    assert "text_embedding_distill" not in losses
    assert "cls_distill" in losses
    assert "dfl_distill" in losses


def test_teacher_head_mismatch_fails_fast():
    model_state = {
        "model.5.cv2.weight": torch.zeros(2, 2),
        "model.5.cv3.weight": torch.zeros(2, 2),
        "model.1.weight": torch.zeros(1),
    }
    teacher_state = {
        "model.5.cv2.weight": torch.zeros(3, 2),
        "model.5.cv3.weight": torch.zeros(2, 2),
        "model.1.weight": torch.zeros(1),
    }

    with pytest.raises(RuntimeError, match="detection head"):
        DistillationTrainerText._build_checked_state_dict(model_state, teacher_state, "model.5.")


def test_grounding_json_resolution_requires_explicit_choice_when_ambiguous(tmp_path):
    yaml_path = tmp_path / "dataset.yaml"
    image_dir = tmp_path / "train" / "images"
    image_dir.mkdir(parents=True)
    yaml_path.write_text(yaml.safe_dump({"path": str(tmp_path), "train": "train", "nc": 1, "names": ["item"]}), "utf-8")
    (tmp_path / "a.json").write_text("{}", "utf-8")
    (tmp_path / "b.json").write_text("{}", "utf-8")

    with pytest.raises(FileExistsError, match="grounding_json"):
        resolve_grounding_json(tmp_path)

    config = build_text_image_data_config(str(yaml_path), str(tmp_path / "b.json"))
    assert config["train"]["grounding_data"][0]["json_file"] == str((tmp_path / "b.json").resolve())
