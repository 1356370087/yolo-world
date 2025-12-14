# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from pathlib import Path

from ultralytics.data import YOLOConcatDataset, build_grounding, build_yolo_dataset
from ultralytics.data.utils import check_det_dataset
from ultralytics.models.yolo.world import WorldTrainer
from ultralytics.utils import DATASETS_DIR, DEFAULT_CFG, LOGGER, YAML
from ultralytics.utils.torch_utils import unwrap_model


class WorldTrainerFromScratch(WorldTrainer):
    """
    A class extending the WorldTrainer for training a world model from scratch on open-set datasets.

    This trainer specializes in handling mixed datasets including both object detection and grounding datasets,
    supporting training YOLO-World models with combined vision-language capabilities.

    Attributes:
        cfg (dict): Configuration dictionary with default parameters for model training.
        overrides (dict): Dictionary of parameter overrides to customize the configuration.
        _callbacks (list): List of callback functions to be executed during different stages of training.
        data (dict): Final processed data configuration containing train/val paths and metadata.
        training_data (dict): Dictionary mapping training dataset paths to their configurations.

    Methods:
        build_dataset: Build YOLO Dataset for training or validation with mixed dataset support.
        get_dataset: Get train and validation paths from data dictionary.
        plot_training_labels: Skip label plotting for YOLO-World training.
        final_eval: Perform final evaluation and validation for the YOLO-World model.

    Examples:
        >>> from ultralytics.models.yolo.world.train_world import WorldTrainerFromScratch
        >>> from ultralytics import YOLOWorld
        >>> data = dict(
        ...     train=dict(
        ...         yolo_data=["Objects365.yaml"],
        ...         grounding_data=[
        ...             dict(
        ...                 img_path="flickr30k/images",
        ...                 json_file="flickr30k/final_flickr_separateGT_train.json",
        ...             ),
        ...             dict(
        ...                 img_path="GQA/images",
        ...                 json_file="GQA/final_mixed_train_no_coco.json",
        ...             ),
        ...         ],
        ...     ),
        ...     val=dict(yolo_data=["lvis.yaml"]),
        ... )
        >>> model = YOLOWorld("yolov8s-worldv2.yaml")
        >>> model.train(data=data, trainer=WorldTrainerFromScratch)
    """

    def __init__(self, cfg=DEFAULT_CFG, overrides=None, _callbacks=None):
        """
        Initialize a WorldTrainerFromScratch object.

        This initializes a trainer for YOLO-World models from scratch, supporting mixed datasets including both
        object detection and grounding datasets for vision-language capabilities.

        Args:
            cfg (dict): Configuration dictionary with default parameters for model training.
            overrides (dict, optional): Dictionary of parameter overrides to customize the configuration.
            _callbacks (list, optional): List of callback functions to be executed during different stages of training.

        Examples:
            >>> from ultralytics.models.yolo.world.train_world import WorldTrainerFromScratch
            >>> from ultralytics import YOLOWorld
            >>> data = dict(
            ...     train=dict(
            ...         yolo_data=["Objects365.yaml"],
            ...         grounding_data=[
            ...             dict(
            ...                 img_path="flickr30k/images",
            ...                 json_file="flickr30k/final_flickr_separateGT_train.json",
            ...             ),
            ...         ],
            ...     ),
            ...     val=dict(yolo_data=["lvis.yaml"]),
            ... )
            >>> model = YOLOWorld("yolov8s-worldv2.yaml")
            >>> model.train(data=data, trainer=WorldTrainerFromScratch)
        """
        if overrides is None:
            overrides = {}
        super().__init__(cfg, overrides, _callbacks)

    def build_dataset(self, img_path, mode="train", batch=None):
        """
        Build YOLO Dataset for training or validation.

        This method constructs appropriate datasets based on the mode and input paths, handling both
        standard YOLO datasets and grounding datasets with different formats.

        Args:
            img_path (list[str] | str): Path to the folder containing images or list of paths.
            mode (str): 'train' mode or 'val' mode, allowing customized augmentations for each mode.
            batch (int, optional): Size of batches, used for rectangular training/validation.

        Returns:
            (YOLOConcatDataset | Dataset): The constructed dataset for training or validation.
        """
        gs = max(int(unwrap_model(self.model).stride.max() if self.model else 0), 32)
        if mode != "train":
            return build_yolo_dataset(self.args, img_path, batch, self.data, mode=mode, rect=False, stride=gs)
        datasets = [
            build_yolo_dataset(self.args, im_path, batch, self.training_data[im_path], stride=gs, multi_modal=True)
            if isinstance(im_path, str)
            else build_grounding(
                # assign `nc` from validation set to max number of text samples for training consistency
                self.args,
                im_path["img_path"],
                im_path["json_file"],
                batch,
                stride=gs,
                max_samples=self.data["nc"],
            )
            for im_path in img_path
        ]
        self.set_text_embeddings(datasets, batch)  # cache text embeddings to accelerate training
        return YOLOConcatDataset(datasets) if len(datasets) > 1 else datasets[0]

    def _normalize_yaml_data(self, yaml_data: dict) -> dict:
        """
        规范化 YAML 数据为 Ultralytics 内部统一格式。
        
        处理两种格式：
        1. names 为字典格式: {0: "class1", 1: "class2", ...}
        2. names 为列表格式: ["class1", "class2", ...]
        
        统一后的格式：
        {
            "path": str,
            "train": str,
            "val": str,
            "test": str (可选),
            "nc": int,
            "names": list[str]
        }
        
        Args:
            yaml_data (dict): 原始 YAML 数据
            
        Returns:
            dict: 规范化后的数据字典
        """
        normalized = {}
        
        # 复制基础字段
        for key in ["path", "train", "val", "test"]:
            if key in yaml_data:
                normalized[key] = yaml_data[key]
        
        # 处理 names 字段
        if "names" in yaml_data:
            names = yaml_data["names"]
            if isinstance(names, dict):
                # 格式1: names 是字典 {0: "class1", 1: "class2", ...}
                # 转换为列表，按键排序
                sorted_items = sorted(names.items(), key=lambda x: int(x[0]) if str(x[0]).isdigit() else x[0])
                normalized["names"] = [name for _, name in sorted_items]
                normalized["nc"] = len(normalized["names"])
            elif isinstance(names, list):
                # 格式2: names 是列表 ["class1", "class2", ...]
                normalized["names"] = names
                normalized["nc"] = len(names)
            else:
                raise ValueError(f"names 字段必须是字典或列表，但得到 {type(names)}")
        else:
            # 如果没有 names，尝试从 nc 推断
            if "nc" in yaml_data:
                normalized["nc"] = yaml_data["nc"]
                normalized["names"] = [f"class{i}" for i in range(yaml_data["nc"])]
            else:
                raise ValueError("YAML 文件中必须包含 'names' 或 'nc' 字段")
        
        # 确保 nc 字段存在
        if "nc" not in normalized:
            normalized["nc"] = len(normalized["names"])
        
        # 如果 yaml_data 中有 nc，但 names 是字典，使用 names 的长度
        if "nc" in yaml_data and isinstance(yaml_data.get("names"), dict):
            # 已经处理过了，使用 names 的长度
            pass
        
        return normalized

    def get_dataset(self):
        """
        Get train and validation paths from data dictionary.

        Processes the data configuration to extract paths for training and validation datasets,
        handling both YOLO detection datasets and grounding datasets.

        Returns:
            train_path (str): Train dataset path.
            val_path (str): Validation dataset path.

        Raises:
            AssertionError: If train or validation datasets are not found, or if validation has multiple datasets.
        """
        final_data = {}
        data_yaml = self.args.data
        
        # 如果 data_yaml 是字符串路径，则加载并规范化 YAML 文件
        if isinstance(data_yaml, str):
            yaml_path = Path(data_yaml)
            if not yaml_path.exists():
                raise FileNotFoundError(f"YAML 文件不存在: {yaml_path}")
            
            # 加载 YAML 文件
            raw_yaml_data = YAML.load(yaml_path)
            
            # 规范化 YAML 数据
            normalized_data = self._normalize_yaml_data(raw_yaml_data)
            
            # 转换为 WorldTrainerFromScratch 需要的字典格式
            data_yaml = {
                "train": {"yolo_data": [str(yaml_path)]},
                "val": {"yolo_data": [str(yaml_path)]}
            }
            
            # 更新 self.args.data 为字典格式，以便后续方法使用
            self.args.data = data_yaml
            
            # 保存规范化后的数据，供后续使用
            self._normalized_yaml_data = normalized_data
            
            LOGGER.info(f"已加载并规范化 YAML 文件: {yaml_path}")
            LOGGER.info(f"类别数量 (nc): {normalized_data.get('nc', 'N/A')}")
            LOGGER.info(f"类别名称: {normalized_data.get('names', [])[:5]}{'...' if len(normalized_data.get('names', [])) > 5 else ''}")
        
        assert isinstance(data_yaml, dict), f"data 参数必须是字典或字符串路径，但得到 {type(data_yaml)}"
        assert data_yaml.get("train", False), "train dataset not found"  # object365.yaml
        assert data_yaml.get("val", False), "validation dataset not found"  # lvis.yaml

        # data = {k: [check_det_dataset(d) for d in v.get("yolo_data", [])] for k, v in data_yaml.items()}
        # 修复：只处理字典类型的值，跳过 names(list) 和 nc(int)
        data = {k: [check_det_dataset(d) for d in v.get("yolo_data", [])]
                for k, v in data_yaml.items() if isinstance(v, dict)}
        
        # 如果之前规范化了 YAML 数据，使用规范化后的 names 和 nc 覆盖 check_det_dataset 返回的数据
        if hasattr(self, '_normalized_yaml_data'):
            normalized = self._normalized_yaml_data
            for k in data:
                for d in data[k]:
                    # 使用规范化后的 names（转换为字典格式以保持兼容性）和 nc
                    if "names" in normalized:
                        # 将列表格式转换为字典格式，以兼容需要字典格式的代码
                        names_list = normalized["names"]
                        d["names"] = {i: name for i, name in enumerate(names_list)}
                    if "nc" in normalized:
                        d["nc"] = normalized["nc"]

        assert len(data["val"]) == 1, f"Only support validating on 1 dataset for now, but got {len(data['val'])}."
        val_split = "minival" if "lvis" in data["val"][0]["val"] else "val"
        for d in data["val"]:
            if d.get("minival") is None:  # for lvis dataset
                continue
            d["minival"] = str(d["path"] / d["minival"])
        for s in {"train", "val"}:
            final_data[s] = [d["train" if s == "train" else val_split] for d in data[s]]
            # save grounding data if there's one
            grounding_data = data_yaml[s].get("grounding_data")
            if grounding_data is None:
                continue
            grounding_data = grounding_data if isinstance(grounding_data, list) else [grounding_data]
            for g in grounding_data:
                assert isinstance(g, dict), f"Grounding data should be provided in dict format, but got {type(g)}"
                for k in {"img_path", "json_file"}:
                    path = Path(g[k])
                    if not path.exists() and not path.is_absolute():
                        g[k] = str((DATASETS_DIR / g[k]).resolve())  # path relative to DATASETS_DIR
            final_data[s] += grounding_data
        # assign the first val dataset as currently only one validation set is supported
        data["val"] = data["val"][0]
        final_data["val"] = final_data["val"][0]
        # NOTE: to make training work properly, set `nc` and `names`
        # 如果之前规范化了 YAML 数据，优先使用规范化后的数据
        if hasattr(self, '_normalized_yaml_data'):
            normalized = self._normalized_yaml_data
            final_data["nc"] = normalized["nc"]
            names_list = normalized["names"]  # 列表格式，符合统一格式要求
            # 同时保存字典格式以兼容需要字典格式的代码（如 dataset.py 中的 names.values()）
            final_data["names"] = {i: name for i, name in enumerate(names_list)}
        else:
            # 使用 check_det_dataset 返回的数据
            final_data["nc"] = data["val"]["nc"]
            names = data["val"]["names"]
            if isinstance(names, dict):
                # 保持字典格式（兼容性）
                final_data["names"] = names
            elif isinstance(names, list):
                # 列表格式转换为字典格式
                final_data["names"] = {i: name for i, name in enumerate(names)}
            else:
                final_data["names"] = names  # 保持原样，但记录警告
                LOGGER.warning(f"names 格式未知: {type(names)}")
        # NOTE: add path with lvis path
        final_data["path"] = data["val"]["path"]
        final_data["channels"] = data["val"]["channels"]
        self.data = final_data
        if self.args.single_cls:  # consistent with base trainer
            LOGGER.info("Overriding class names with single class.")
            self.data["names"] = {0: "object"}  # 字典格式，兼容需要字典格式的代码
            self.data["nc"] = 1
        self.training_data = {}
        for d in data["train"]:
            if self.args.single_cls:
                d["names"] = {0: "object"}  # 字典格式，兼容需要字典格式的代码
                d["nc"] = 1
            else:
                # 确保 training_data 中的 names 是字典格式（兼容性）
                if "names" in d:
                    names = d["names"]
                    if isinstance(names, list):
                        # 列表格式转换为字典格式
                        d["names"] = {i: name for i, name in enumerate(names)}
                    elif not isinstance(names, dict):
                        LOGGER.warning(f"training_data 中的 names 格式未知: {type(names)}")
            self.training_data[d["train"]] = d
        return final_data

    def plot_training_labels(self):
        """Skip label plotting for YOLO-World training."""
        pass

    def final_eval(self):
        """
        Perform final evaluation and validation for the YOLO-World model.

        Configures the validator with appropriate dataset and split information before running evaluation.

        Returns:
            (dict): Dictionary containing evaluation metrics and results.
        """
        val = self.args.data["val"]["yolo_data"][0]
        self.validator.args.data = val
        self.validator.args.split = "minival" if isinstance(val, str) and "lvis" in val else "val"
        return super().final_eval()
