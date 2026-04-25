"""Text-image distillation entrypoint for YOLO-World."""

import argparse
import os
import warnings
from pathlib import Path
from urllib.parse import urlparse

import requests
import yaml

warnings.filterwarnings("ignore")


def parse_args():
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="YOLO-World knowledge distillation for text-image datasets")

    parser.add_argument("--teacher", type=str, required=True, help="Teacher model path or URL")
    parser.add_argument("--student", type=str, default="yolov8s-worldv2.pt", help="Student model")
    parser.add_argument("--data", type=str, required=True, help="Dataset YAML path")
    parser.add_argument(
        "--grounding_json",
        type=str,
        default="",
        help="Explicit grounding JSON path; otherwise the YAML directory must contain exactly one JSON file",
    )

    parser.add_argument("--epochs", type=int, default=300, help="Training epochs")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size")
    parser.add_argument("--device", type=str, default="3", help="Training device")
    parser.add_argument("--workers", type=int, default=8, help="Dataloader workers")
    parser.add_argument("--optimizer", type=str, default="SGD", help="Optimizer")
    parser.add_argument("--lr0", type=float, default=0.01, help="Initial learning rate")
    parser.add_argument("--lrf", type=float, default=0.01, help="Final learning rate factor")
    parser.add_argument("--momentum", type=float, default=0.937, help="Momentum")
    parser.add_argument("--weight_decay", type=float, default=0.0005, help="Weight decay")
    parser.add_argument("--warmup_epochs", type=float, default=3.0, help="Warmup epochs")
    parser.add_argument("--amp", action="store_true", default=True, help="Enable AMP")
    parser.add_argument("--cache", action="store_true", default=False, help="Cache images in memory")

    parser.add_argument("--alpha_feature", type=float, default=4.0, help="Feature distillation weight")
    parser.add_argument("--alpha_response", type=float, default=1.0, help="Response distillation weight")
    parser.add_argument("--alpha_attention", type=float, default=1.0, help="Attention distillation weight")
    parser.add_argument("--alpha_relation", type=float, default=0.0, help="Relation distillation weight")
    parser.add_argument("--alpha_hard", type=float, default=1.0, help="Hard loss weight")
    parser.add_argument("--temperature", type=float, default=4.0, help="Distillation temperature")
    parser.add_argument("--use_attention", action="store_true", default=True, help="Use attention in feature distill")
    parser.add_argument("--progressive_distill", action="store_true", default=True, help="Use progressive distill")
    parser.add_argument(
        "--teacher_conf_thres",
        type=float,
        default=0.25,
        help="Teacher confidence threshold; only used when student/teacher outputs are structurally compatible",
    )

    parser.add_argument(
        "--text_embedding_weight",
        type=float,
        default=0.0,
        help="Deprecated and currently disabled; kept for compatibility and ignored during training",
    )
    parser.add_argument(
        "--adaptive_weight_schedule",
        action="store_true",
        default=True,
        help="Use adaptive hard/distill weighting for text-image training",
    )

    parser.add_argument("--project", type=str, default="runs/distillation_text", help="Project directory")
    parser.add_argument("--name", type=str, default="", help="Run name")
    parser.add_argument("--exist_ok", action="store_true", help="Overwrite existing run")
    parser.add_argument("--save_period", type=int, default=-1, help="Checkpoint save period")
    parser.add_argument("--plots", action="store_true", default=True, help="Save plots")
    parser.add_argument("--val", action="store_true", default=True, help="Run validation")

    parser.add_argument("--resume", type=str, default="", help="Resume training")
    parser.add_argument("--pretrained", type=str, default="", help="Pretrained weights")
    return parser.parse_args()


def download_model_from_url(url: str, local_dir: str = "/workspace/yolo-world/weights") -> str:
    """Download a remote teacher checkpoint."""
    print(f"\n正在下载教师模型: {url}")
    Path(local_dir).mkdir(parents=True, exist_ok=True)
    parsed_url = urlparse(url)
    filename = os.path.basename(parsed_url.path) or "teacher_model.pt"
    local_path = os.path.join(local_dir, filename)
    try:
        response = requests.get(url, stream=True, timeout=300)
        response.raise_for_status()
        with open(local_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
        print(f"\n教师模型下载完成: {local_path}")
        return local_path
    except Exception as exc:
        print(f"\n教师模型下载失败: {exc}")
        raise


def prepare_teacher_model_path(model_path: str) -> str:
    """Resolve local or remote teacher model path."""
    if model_path.startswith(("http://", "https://")):
        return download_model_from_url(model_path)
    return model_path


def resolve_grounding_json(data_root: Path, grounding_json: str | None = None) -> Path:
    """Resolve grounding JSON path and reject ambiguous auto-discovery."""
    if grounding_json:
        json_path = Path(grounding_json).expanduser().resolve()
        if not json_path.exists():
            raise FileNotFoundError(f"Grounding JSON 文件未找到: {json_path}")
        return json_path

    json_files = sorted(data_root.glob("*.json"))
    if not json_files:
        raise FileNotFoundError(f"在 {data_root} 中未找到 JSON 文件，text_image 模式需要 grounding JSON。")
    if len(json_files) > 1:
        json_names = ", ".join(path.name for path in json_files)
        raise FileExistsError(
            f"在 {data_root} 中发现多个 JSON 文件: {json_names}。请通过 --grounding_json 显式指定。"
        )
    return json_files[0]


def build_text_image_data_config(yaml_path_str: str, grounding_json: str | None = None):
    """Build the mixed YOLO + grounding data dict expected by WorldTrainerFromScratch."""
    yaml_path = Path(yaml_path_str).resolve()
    if not yaml_path.exists():
        raise FileNotFoundError(f"YAML 文件未找到: {yaml_path}")

    data_root = yaml_path.parent
    json_file = resolve_grounding_json(data_root, grounding_json)
    print(f"使用 Grounding JSON 文件: {json_file}")

    with open(yaml_path, "r", encoding="utf-8") as f:
        yaml_content = yaml.safe_load(f)

    train_dir_name = yaml_content.get("train", "train")
    base_path = Path(yaml_content.get("path", str(data_root)))
    if not base_path.is_absolute():
        base_path = data_root / base_path

    train_path_candidate_1 = base_path / train_dir_name / "images"
    train_path_candidate_2 = base_path / train_dir_name
    train_img_path = str(train_path_candidate_1 if train_path_candidate_1.exists() else train_path_candidate_2)
    print(f"Grounding 图片路径设为: {train_img_path}")

    data_config = {
        "train": {
            "yolo_data": [str(yaml_path)],
            "grounding_data": [
                {
                    "img_path": train_img_path,
                    "json_file": str(json_file),
                }
            ],
        },
        "val": {"yolo_data": [str(yaml_path)]},
    }

    if "names" in yaml_content:
        data_config["names"] = yaml_content["names"]
    if "nc" in yaml_content:
        data_config["nc"] = yaml_content["nc"]

    return data_config


def main():
    """CLI entrypoint."""
    args = parse_args()
    from distillation_text.distillation_trainer_text import DistillationTrainerText

    teacher_path = prepare_teacher_model_path(args.teacher)
    if not os.path.exists(teacher_path):
        raise FileNotFoundError(f"教师模型不存在: {teacher_path}")

    print("=" * 80)
    print("YOLO-World 知识蒸馏训练 - Text-Image 数据集专用".center(80))
    print("=" * 80)

    print("正在构建 Text-Image 混合数据配置...")
    try:
        data_cfg = build_text_image_data_config(args.data, args.grounding_json)
    except Exception as exc:
        print(f"错误: 构建 text_image 数据配置失败: {exc}")
        return None

    train_args = {
        "model": args.student,
        "data": data_cfg,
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
        "alpha_feature": args.alpha_feature,
        "alpha_response": args.alpha_response,
        "alpha_attention": args.alpha_attention,
        "alpha_relation": args.alpha_relation,
        "alpha_hard": args.alpha_hard,
        "distill_temperature": args.temperature,
        "use_attention": args.use_attention,
        "progressive_distill": args.progressive_distill,
        "teacher_conf_thres": getattr(args, "teacher_conf_thres", None),
        "text_embedding_weight": args.text_embedding_weight,
        "adaptive_weight_schedule": args.adaptive_weight_schedule,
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
        trainer = DistillationTrainerText(overrides=train_args)
        trainer.train()
        print(f"\n训练完成，最佳模型: {trainer.best}")
        return trainer.best
    except Exception as exc:
        print(f"\n训练过程中发生错误: {exc}")
        import traceback

        traceback.print_exc()
        return None


if __name__ == "__main__":
    main()
