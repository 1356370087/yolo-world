from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

import distillation_trainer as distillation_trainer_module
from distillation_loss import FeatureDistillationModule
from distillation_trainer import DistillationTrainer


class DummyHead(nn.Module):
    def __init__(self, nc=3, reg_max=16, nl=3):
        super().__init__()
        self.nc = nc
        self.reg_max = reg_max
        self.nl = nl


class DummyWorldModel(nn.Module):
    def __init__(self, nc=3, reg_max=16, nl=3):
        super().__init__()
        self.stem = nn.Conv2d(3, 8, kernel_size=1)
        self.model = nn.ModuleList([DummyHead(nc=nc, reg_max=reg_max, nl=nl)])


class DummyCheckpointModel:
    def __init__(self, yaml=None, args=None, nc=None, state_dict=None):
        self.yaml = yaml
        self.args = args or {}
        self.model = [SimpleNamespace(nc=nc)] if nc is not None else []
        self._state_dict = state_dict or {"model.0.weight": torch.zeros(1)}

    def float(self):
        return self

    def state_dict(self):
        return self._state_dict


def make_training_outputs(nc=3, reg_max=16):
    no = nc + reg_max * 4
    return [
        torch.randn(2, no, 4, 4),
        torch.randn(2, no, 2, 2),
        torch.randn(2, no, 1, 1),
    ]


def test_teacher_checkpoint_requires_explicit_cfg_when_filename_is_generic():
    teacher_ckpt = {"model": {"model.0.weight": torch.zeros(1)}}

    with pytest.raises(ValueError, match="Unable to determine teacher model config"):
        DistillationTrainer._resolve_teacher_model_spec(teacher_ckpt, "runs/detect/train/weights/best.pt")


def test_teacher_checkpoint_prefers_embedded_yaml_and_nc_metadata():
    teacher_ckpt = {
        "ema": DummyCheckpointModel(
            yaml={"nc": 11, "backbone": [], "head": []},
            args={"model": "ignored.yaml"},
            nc=11,
        )
    }

    spec = DistillationTrainer._resolve_teacher_model_spec(teacher_ckpt, "weights/custom_teacher.pt")

    assert spec["cfg"] == {"nc": 11, "backbone": [], "head": []}
    assert spec["cfg_source"] == "checkpoint.yaml"
    assert spec["nc"] == 11
    assert spec["nc_source"] == "checkpoint.head.nc"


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
        DistillationTrainer._build_checked_state_dict(model_state, teacher_state, "model.5.")


def test_response_output_parser_uses_head_metadata():
    trainer = DistillationTrainer.__new__(DistillationTrainer)
    trainer.device = torch.device("cpu")

    parsed = trainer._parse_model_outputs(make_training_outputs(nc=5, reg_max=8), DummyWorldModel(nc=5, reg_max=8))

    assert len(parsed["levels"]) == 3
    assert parsed["levels"][0]["cls"].shape[-1] == 5
    assert parsed["levels"][0]["dfl"].shape[-1] == 32
    assert parsed["levels"][0]["box"] is None


def test_response_distillation_rejects_incompatible_head_structure():
    trainer = DistillationTrainer.__new__(DistillationTrainer)
    trainer.alpha_response = 1.0
    trainer.model = DummyWorldModel(nc=3, reg_max=16, nl=3)
    trainer.teacher_model = DummyWorldModel(nc=4, reg_max=16, nl=3)

    with pytest.raises(RuntimeError, match="matching class count"):
        trainer._configure_response_distillation()


def test_feature_alignment_parameters_are_part_of_optimizer_and_update():
    trainer = DistillationTrainer.__new__(DistillationTrainer)
    trainer.data = {"nc": 3}

    model = DummyWorldModel()
    model.distill_feature_module = FeatureDistillationModule([8], [16], use_attention=True)
    optimizer = DistillationTrainer.build_optimizer(
        trainer,
        model=model,
        name="SGD",
        lr=0.01,
        momentum=0.9,
        decay=0.0,
        iterations=1,
    )

    optimizer_param_ids = {id(param) for group in optimizer.param_groups for param in group["params"]}
    feature_param = next(model.distill_feature_module.parameters())
    assert id(feature_param) in optimizer_param_ids

    student_features = [torch.randn(2, 8, 4, 4, requires_grad=True)]
    teacher_features = [torch.randn(2, 16, 4, 4)]
    before = model.distill_feature_module.align_modules[0][0].weight.detach().clone()
    loss = model.distill_feature_module(student_features, teacher_features)
    loss.backward()
    optimizer.step()

    after = model.distill_feature_module.align_modules[0][0].weight.detach()
    assert not torch.equal(before, after)


def test_stop_signal_is_broadcast_to_all_ranks(monkeypatch):
    trainer = DistillationTrainer.__new__(DistillationTrainer)
    trainer.world_size = 2

    captured = {}

    def fake_broadcast_object_list(values, src):
        captured["payload"] = values[0]
        values[0] = True

    monkeypatch.setattr(distillation_trainer_module, "RANK", 1)
    monkeypatch.setattr(torch.distributed, "broadcast_object_list", fake_broadcast_object_list)

    assert trainer._broadcast_stop_signal(False) is True
    assert captured["payload"] is None
