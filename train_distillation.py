"""
Image-only YOLO-World distillation entrypoint.
"""

import argparse
import os
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")


def parse_args():
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="YOLO-World knowledge distillation training (local teacher only)")
    bool_action = argparse.BooleanOptionalAction

    parser.add_argument(
        "--teacher",
        type=str,
        required=True,
        help="local teacher checkpoint path (.pt only, must contain or be recoverable to the original teacher config)",
    )
    parser.add_argument(
        "--teacher_cfg",
        "--teacher-cfg",
        dest="teacher_cfg",
        type=str,
        default="",
        help="explicit teacher model yaml/config when the checkpoint cannot be reconstructed from its metadata",
    )
    parser.add_argument("--student", type=str, default="yolov8s-worldv2.pt", help="student model")
    parser.add_argument("--data", type=str, default="/home/zhz/workspace/python/yolo-world/data/military/data.yaml", help="dataset yaml")

    parser.add_argument("--epochs", type=int, default=300, help="training epochs")
    parser.add_argument("--batch", type=int, default=16, help="batch size")
    parser.add_argument("--imgsz", type=int, default=640, help="image size")
    parser.add_argument("--device", type=str, default="3", help="training device")
    parser.add_argument("--workers", type=int, default=8, help="dataloader workers")
    parser.add_argument("--optimizer", type=str, default="SGD", help="optimizer")
    parser.add_argument("--lr0", type=float, default=0.01, help="initial learning rate")
    parser.add_argument("--lrf", type=float, default=0.01, help="final learning rate factor")
    parser.add_argument("--momentum", type=float, default=0.937, help="momentum")
    parser.add_argument("--weight_decay", type=float, default=0.0005, help="weight decay")
    parser.add_argument("--warmup_epochs", type=float, default=3.0, help="warmup epochs")
    parser.add_argument("--amp", action=bool_action, default=True, help="enable AMP training")
    parser.add_argument("--cache", action="store_true", default=False, help="cache images in memory")

    parser.add_argument("--alpha_feature", type=float, default=2.0, help="feature distillation weight")
    parser.add_argument("--alpha_response", type=float, default=1.0, help="response distillation weight")
    parser.add_argument("--alpha_relation", type=float, default=0.0, help="relation distillation weight")
    parser.add_argument("--alpha_hard", type=float, default=0.5, help="hard-label loss weight")
    parser.add_argument("--temperature", type=float, default=3.0, help="distillation temperature")
    parser.add_argument(
        "--use_attention",
        "--use-attention",
        dest="use_attention",
        action=bool_action,
        default=True,
        help="use attention in feature distillation",
    )
    parser.add_argument(
        "--progressive_distill",
        "--progressive-distill",
        dest="progressive_distill",
        action=bool_action,
        default=True,
        help="use progressive distillation weighting",
    )

    parser.add_argument("--project", type=str, default="runs/distillation", help="project directory")
    parser.add_argument("--name", type=str, default="", help="experiment name")
    parser.add_argument("--exist_ok", action="store_true", help="allow existing experiment directory")
    parser.add_argument("--save_period", type=int, default=-1, help="checkpoint save period")
    parser.add_argument("--plots", action=bool_action, default=True, help="save plots")
    parser.add_argument("--val", action=bool_action, default=True, help="run validation")

    parser.add_argument("--resume", type=str, default="", help="resume checkpoint")
    parser.add_argument("--pretrained", type=str, default="", help="pretrained weights")
    return parser.parse_args()


def prepare_teacher_model_path(model_path: str) -> str:
    """Resolve a local teacher model path."""
    if model_path.startswith(("http://", "https://")):
        raise ValueError("Remote teacher URLs are not supported in train_distillation.py; provide a local .pt file.")
    return model_path


def main():
    """Entrypoint."""
    args = parse_args()
    from distillation_trainer import DistillationTrainer

    teacher_path = prepare_teacher_model_path(args.teacher)
    if not os.path.exists(teacher_path):
        raise FileNotFoundError(f"Teacher model not found: {teacher_path}")

    print("=" * 80)
    print("YOLO-World Distillation Training - Image-Only Dataset".center(80))
    print("=" * 80)
    print("Using standard image-only dataset mode (no caption data, but class text embeddings are still required)")
    print("Teacher checkpoint must be local and reconstructable from checkpoint metadata or --teacher_cfg.")

    train_args = {
        "model": args.student,
        "data": str(Path(args.data).absolute()),
        "epochs": args.epochs,
        "batch": args.batch,
        "imgsz": args.imgsz,
        "device": args.device,
        "workers": args.workers,
        "optimizer": args.optimizer,
        "lr0": args.lr0,
        "lrf": args.lrf,
        "momentum": args.momentum,
        "weight_decay": args.weight_decay,
        "warmup_epochs": args.warmup_epochs,
        "amp": args.amp,
        "cache": args.cache,
        "teacher_model": teacher_path,
        "teacher_cfg": args.teacher_cfg or None,
        "alpha_feature": args.alpha_feature,
        "alpha_response": args.alpha_response,
        "alpha_relation": args.alpha_relation,
        "alpha_hard": args.alpha_hard,
        "distill_temperature": args.temperature,
        "use_attention": args.use_attention,
        "progressive_distill": args.progressive_distill,
        "project": args.project,
        "name": args.name,
        "exist_ok": args.exist_ok,
        "save_period": args.save_period,
        "plots": args.plots,
        "val": args.val,
    }

    if args.pretrained:
        train_args["pretrained"] = args.pretrained
    if args.resume:
        train_args["resume"] = args.resume

    try:
        trainer = DistillationTrainer(overrides=train_args)
        trainer.train()
        print(f"\nTraining completed. Best model: {trainer.best}")
        return trainer.best
    except Exception as e:
        print(f"\nTraining failed: {e}")
        import traceback

        traceback.print_exc()
        return None


if __name__ == "__main__":
    main()
