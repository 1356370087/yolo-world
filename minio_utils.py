"""
MinIO工具脚本
用于YOLO-World Docker容器与MinIO对象存储的数据交互

功能：
1. 从MinIO下载数据集和配置文件
2. 训练完成后上传结果到MinIO
3. 支持断点续传和并发下载

环境变量配置：
    MINIO_ENDPOINT: MinIO服务器地址 (例如: minio.example.com:9000)
    MINIO_ACCESS_KEY: MinIO访问密钥
    MINIO_SECRET_KEY: MinIO密钥
    MINIO_SECURE: 是否使用HTTPS (true/false, 默认false)
    MINIO_BUCKET: MinIO桶名称
"""

import os
import sys
import yaml
import shutil
import zipfile
import tempfile
from pathlib import Path
from typing import Optional, List
from minio import Minio
from minio.error import S3Error
import urllib3


class MinIOManager:
    """MinIO管理器类"""
    
    def __init__(
        self,
        endpoint: Optional[str] = None,
        access_key: Optional[str] = None,
        secret_key: Optional[str] = None,
        secure: bool = False,
        bucket: Optional[str] = None
    ):
        """
        初始化MinIO客户端
        
        Args:
            endpoint: MinIO服务器地址
            access_key: 访问密钥
            secret_key: 密钥
            secure: 是否使用HTTPS
            bucket: 桶名称
        """
        # 从环境变量或参数获取配置
        self.endpoint = endpoint or os.getenv('MINIO_ENDPOINT')
        self.access_key = access_key or os.getenv('MINIO_ACCESS_KEY')
        self.secret_key = secret_key or os.getenv('MINIO_SECRET_KEY')
        self.secure = secure or os.getenv('MINIO_SECURE', 'false').lower() == 'true'
        self.bucket = bucket or os.getenv('MINIO_BUCKET')
        
        if not all([self.endpoint, self.access_key, self.secret_key, self.bucket]):
            raise ValueError(
                "MinIO配置不完整。请设置环境变量: "
                "MINIO_ENDPOINT, MINIO_ACCESS_KEY, MINIO_SECRET_KEY, MINIO_BUCKET"
            )
        
        # 初始化MinIO客户端
        try:
            # 禁用SSL警告（如果使用自签名证书）
            urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
            
            self.client = Minio(
                endpoint=self.endpoint,
                access_key=self.access_key,
                secret_key=self.secret_key,
                secure=self.secure,
                http_client=urllib3.PoolManager(
                    timeout=urllib3.Timeout.DEFAULT_TIMEOUT,
                    cert_reqs='CERT_NONE' if not self.secure else 'CERT_REQUIRED',
                    retries=urllib3.Retry(
                        total=3,
                        backoff_factor=1,
                        status_forcelist=[500, 502, 503, 504]
                    )
                )
            )
            
            # 检查桶是否存在
            if not self.client.bucket_exists(bucket_name=self.bucket):
                raise ValueError(f"MinIO桶 '{self.bucket}' 不存在")
                
            print(f"✓ MinIO连接成功: {self.endpoint}/{self.bucket}")
            
        except Exception as e:
            raise ConnectionError(f"无法连接到MinIO服务器: {e}")
    
    def download_file(self, object_name: str, file_path: str) -> bool:
        """
        从MinIO下载单个文件
        
        Args:
            object_name: MinIO中的对象路径
            file_path: 本地保存路径
            
        Returns:
            是否下载成功
        """
        try:
            # 确保目标目录存在
            Path(file_path).parent.mkdir(parents=True, exist_ok=True)
            
            # 下载文件
            self.client.fget_object(bucket_name=self.bucket, object_name=object_name, file_path=file_path)
            print(f"  ✓ 下载: {object_name} -> {file_path}")
            return True
            
        except S3Error as e:
            print(f"  ✗ 下载失败 {object_name}: {e}")
            return False
    
    def download_directory(self, prefix: str, local_dir: str) -> int:
        """
        递归下载MinIO中的目录
        
        Args:
            prefix: MinIO中的目录前缀
            local_dir: 本地目录路径
            
        Returns:
            下载的文件数量
        """
        print(f"\n下载目录: {prefix} -> {local_dir}")
        
        # 确保本地目录存在
        Path(local_dir).mkdir(parents=True, exist_ok=True)
        
        # 列出所有对象
        objects = self.client.list_objects(bucket_name=self.bucket, prefix=prefix, recursive=True)
        
        downloaded = 0
        for obj in objects:
            # 计算本地文件路径
            relative_path = obj.object_name[len(prefix):].lstrip('/')
            local_path = os.path.join(local_dir, relative_path)
            
            # 跳过目录对象
            if obj.object_name.endswith('/'):
                continue
            
            # 下载文件
            if self.download_file(obj.object_name, local_path):
                downloaded += 1
        
        print(f"✓ 完成下载 {downloaded} 个文件\n")
        return downloaded
    
    def upload_file(self, file_path: str, object_name: str, verbose: bool = True) -> bool:
        """
        上传单个文件到MinIO
        
        Args:
            file_path: 本地文件路径
            object_name: MinIO中的对象路径
            verbose: 是否打印详细日志
            
        Returns:
            是否上传成功
        """
        try:
            self.client.fput_object(bucket_name=self.bucket, object_name=object_name, file_path=file_path)
            if verbose:
                print(f"  ✓ 上传: {file_path} -> {object_name}")
            return True
            
        except Exception as e:
            print(f"  ✗ 上传失败 {file_path}: {e}")
            return False
    
    def upload_directory(self, local_dir: str, prefix: str, verbose: bool = True) -> int:
        """
        递归上传本地目录到MinIO
        
        Args:
            local_dir: 本地目录路径
            prefix: MinIO中的目录前缀
            verbose: 是否打印详细日志
            
        Returns:
            上传的文件数量
        """
        if verbose:
            print(f"\n上传目录: {local_dir} -> {prefix}")
        
        local_path = Path(local_dir)
        if not local_path.exists():
            print(f"✗ 本地目录不存在: {local_dir}")
            return 0
        
        uploaded = 0
        for file_path in local_path.rglob('*'):
            if file_path.is_file():
                # 计算相对路径
                relative_path = file_path.relative_to(local_path)
                object_name = f"{prefix}/{relative_path}".replace('\\', '/')
                
                # 上传文件
                if self.upload_file(str(file_path), object_name, verbose=verbose):
                    uploaded += 1
        
        if verbose:
            print(f"✓ 完成上传 {uploaded} 个文件\n")
        return uploaded
    
    def download_dataset(self, dataset_prefix: str, local_data_dir: str = "/workspace/yolo-world/data") -> bool:
        """
        下载完整数据集（支持压缩包和目录两种形式）
        
        支持的格式：
        1. 压缩包模式：dataset_prefix指向.zip文件（例如: datasets/military.zip）
        2. 目录模式：dataset_prefix指向目录（例如: datasets/military）
        
        Args:
            dataset_prefix: MinIO中数据集的路径（可以是.zip文件或目录前缀）
            local_data_dir: 本地数据目录
            
        Returns:
            是否下载成功
        """
        print("="*80)
        print("开始从MinIO下载数据集".center(80))
        print("="*80)
        
        try:
            # 检查是否是压缩包格式
            if dataset_prefix.endswith('.zip'):
                return self._download_dataset_from_zip(dataset_prefix, local_data_dir)
            else:
                return self._download_dataset_from_directory(dataset_prefix, local_data_dir)
                
        except Exception as e:
            print(f"\n✗ 数据集下载失败: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def _find_file(self, root_dir: str, filename: str) -> Optional[str]:
        """
        递归查找文件
        
        Args:
            root_dir: 根目录
            filename: 要查找的文件名
            
        Returns:
            文件的完整路径，如果未找到则返回None
        """
        for root, dirs, files in os.walk(root_dir):
            if filename in files:
                return os.path.join(root, filename)
        return None
    
    def _print_directory_tree(self, root_dir: str, prefix: str = "", max_depth: int = 3, current_depth: int = 0):
        """
        打印目录树结构
        
        Args:
            root_dir: 根目录
            prefix: 前缀（用于缩进）
            max_depth: 最大深度
            current_depth: 当前深度
        """
        if current_depth >= max_depth:
            return
        
        try:
            items = sorted(os.listdir(root_dir))
            # 限制显示数量，避免输出过多
            if len(items) > 20:
                items = items[:10] + ['...'] + items[-10:]
            
            for i, item in enumerate(items):
                if item == '...':
                    print(f"{prefix}    ...")
                    continue
                
                is_last = (i == len(items) - 1)
                current_prefix = "└── " if is_last else "├── "
                print(f"{prefix}{current_prefix}{item}")
                
                item_path = os.path.join(root_dir, item)
                if os.path.isdir(item_path) and item != '...':
                    extension = "    " if is_last else "│   "
                    self._print_directory_tree(item_path, prefix + extension, max_depth, current_depth + 1)
        except PermissionError:
            print(f"{prefix}    [权限不足]")
    
    def _download_dataset_from_zip(self, zip_object_name: str, local_data_dir: str) -> bool:
        """
        从MinIO下载压缩包格式的数据集并解压
        
        Args:
            zip_object_name: MinIO中的zip文件路径（例如: datasets/military.zip）
            local_data_dir: 本地数据目录
            
        Returns:
            是否下载成功
        """
        print(f"\n检测到压缩包格式: {zip_object_name}")
        
        # 1. 创建临时目录用于下载zip文件
        with tempfile.NamedTemporaryFile(suffix='.zip', delete=False) as tmp_file:
            tmp_zip_path = tmp_file.name
        
        try:
            # 2. 下载zip文件
            print(f"正在下载压缩包...")
            if not self.download_file(zip_object_name, tmp_zip_path):
                raise Exception(f"压缩包下载失败: {zip_object_name}")
            
            # 3. 解压到临时目录
            print(f"正在解压...")
            temp_extract_dir = tempfile.mkdtemp()
            
            try:
                with zipfile.ZipFile(tmp_zip_path, 'r') as zip_ref:
                    # 获取压缩包中的文件列表
                    file_list = zip_ref.namelist()
                    print(f"压缩包包含 {len(file_list)} 个文件/目录")
                    
                    # 解压所有文件到临时目录
                    zip_ref.extractall(temp_extract_dir)
                    print(f"✓ 解压完成")
                
                # 4. 打印解压后的目录结构
                print("\n解压后的目录结构:")
                self._print_directory_tree(temp_extract_dir, max_depth=3)
                
                # 5. 智能查找data.yaml文件
                data_yaml_source = self._find_file(temp_extract_dir, "data.yaml")
                
                if not data_yaml_source:
                    raise Exception("解压后未找到data.yaml文件，请检查压缩包结构")
                
                print(f"\n✓ 找到data.yaml: {data_yaml_source}")
                
                # 6. 确定数据集根目录（data.yaml所在的目录）
                dataset_root = os.path.dirname(data_yaml_source)
                print(f"数据集根目录: {dataset_root}")
                
                # 7. 将数据集内容移动到目标目录
                print(f"\n正在移动文件到: {local_data_dir}")
                Path(local_data_dir).mkdir(parents=True, exist_ok=True)
                
                # 移动所有文件和目录
                for item in os.listdir(dataset_root):
                    src = os.path.join(dataset_root, item)
                    dst = os.path.join(local_data_dir, item)
                    
                    if os.path.exists(dst):
                        if os.path.isdir(dst):
                            shutil.rmtree(dst)
                        else:
                            os.remove(dst)
                    
                    shutil.move(src, dst)
                    print(f"  ✓ 移动: {item}")
                
                print("✓ 文件移动完成")
                
            finally:
                # 清理临时解压目录
                if os.path.exists(temp_extract_dir):
                    shutil.rmtree(temp_extract_dir)
            
            # 8. 最终验证data.yaml
            data_yaml_path = os.path.join(local_data_dir, "data.yaml")
            if not os.path.exists(data_yaml_path):
                raise Exception(f"文件移动后data.yaml不存在: {data_yaml_path}")
            
            # 9. 更新data.yaml中的path为容器内路径
            print(f"\n更新data.yaml配置...")
            with open(data_yaml_path, 'r', encoding='utf-8') as f:
                data_config = yaml.safe_load(f)
            
            data_config['path'] = local_data_dir
            
            with open(data_yaml_path, 'w', encoding='utf-8') as f:
                yaml.dump(data_config, f, default_flow_style=False, allow_unicode=True)
            
            print(f"✓ data.yaml已更新，path设置为: {local_data_dir}")
            
            # 10. 验证数据集目录结构
            print("\n数据集结构验证:")
            for subdir in ['train', 'val', 'test']:
                subdir_path = os.path.join(local_data_dir, subdir)
                if os.path.exists(subdir_path):
                    # 统计images和labels数量
                    images_dir = os.path.join(subdir_path, 'images')
                    labels_dir = os.path.join(subdir_path, 'labels')
                    
                    image_count = len(list(Path(images_dir).glob('*'))) if os.path.exists(images_dir) else 0
                    label_count = len(list(Path(labels_dir).glob('*'))) if os.path.exists(labels_dir) else 0
                    
                    print(f"  ✓ {subdir}/: {image_count} images, {label_count} labels")
                else:
                    print(f"  ⚠ {subdir}/ 不存在（可能不在此数据集中）")
            
            print("\n" + "="*80)
            print("数据集下载并解压完成！".center(80))
            print("="*80)
            return True
            
        finally:
            # 清理临时文件
            if os.path.exists(tmp_zip_path):
                os.remove(tmp_zip_path)
                print(f"\n✓ 已清理临时文件")
    
    def _download_dataset_from_directory(self, dataset_prefix: str, local_data_dir: str) -> bool:
        """
        从MinIO下载目录格式的数据集（原有逻辑）
        
        Args:
            dataset_prefix: MinIO中数据集的前缀路径（例如: datasets/military）
            local_data_dir: 本地数据目录
            
        Returns:
            是否下载成功
        """
        print(f"\n使用目录模式下载: {dataset_prefix}")
        
        # 1. 下载data.yaml配置文件
        data_yaml_object = f"{dataset_prefix}/data.yaml"
        data_yaml_local = os.path.join(local_data_dir, "data.yaml")
        
        if not self.download_file(data_yaml_object, data_yaml_local):
            raise Exception("data.yaml下载失败")
        
        # 2. 读取data.yaml，获取需要下载的子目录
        with open(data_yaml_local, 'r', encoding='utf-8') as f:
            data_config = yaml.safe_load(f)
        
        # 3. 下载train、val、test目录
        subdirs = []
        for key in ['train', 'val', 'test']:
            if key in data_config and data_config[key]:
                subdirs.append(data_config[key])
        
        total_files = 0
        for subdir in subdirs:
            subdir_object = f"{dataset_prefix}/{subdir}"
            subdir_local = os.path.join(local_data_dir, subdir)
            total_files += self.download_directory(subdir_object, subdir_local)
        
        # 4. 更新data.yaml中的path为容器内路径
        data_config['path'] = local_data_dir
        with open(data_yaml_local, 'w', encoding='utf-8') as f:
            yaml.dump(data_config, f, default_flow_style=False, allow_unicode=True)
        
        print("="*80)
        print(f"数据集下载完成！共下载 {total_files} 个文件".center(80))
        print("="*80)
        return True
    
    def upload_training_results(self, local_runs_dir: str = "/workspace/yolo-world/runs", 
                               results_prefix: Optional[str] = None) -> bool:
        """
        上传训练结果到MinIO
        
        Args:
            local_runs_dir: 本地runs目录
            results_prefix: MinIO中的结果前缀（默认自动生成）
            
        Returns:
            是否上传成功
        """
        print("="*80)
        print("开始上传训练结果到MinIO".center(80))
        print("="*80)
        
        try:
            # 如果没有指定prefix，根据数据集名称 + 时间戳自动生成
            if results_prefix is None:
                from datetime import datetime

                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                dataset_name = self._extract_dataset_name()

                if dataset_name:
                    folder_name = f"{dataset_name}_{timestamp}"
                else:
                    folder_name = timestamp

                results_prefix = f"training_results/{folder_name}"
            
            # 上传整个runs目录
            uploaded = self.upload_directory(local_runs_dir, results_prefix)
            
            print("="*80)
            print(f"训练结果上传完成！共上传 {uploaded} 个文件".center(80))
            print(f"MinIO路径: {self.bucket}/{results_prefix}".center(80))
            print("="*80)
            return uploaded > 0
            
        except Exception as e:
            print(f"\n✗ 训练结果上传失败: {e}")
            return False

    @staticmethod
    def _extract_dataset_name() -> Optional[str]:
        """从MINIO_DATASET_PREFIX环境变量中提取数据集名称"""
        dataset_prefix = os.getenv('MINIO_DATASET_PREFIX')
        if not dataset_prefix:
            return None

        # 取路径最后一段并移除末尾斜杠
        basename = dataset_prefix.rstrip('/').split('/')[-1]
        if not basename:
            return None

        # 去掉压缩包扩展名
        name, _ = os.path.splitext(basename)
        candidate = name or basename

        # 如果包含形如"123456_dataset"的前缀，去除纯数字部分
        if '_' in candidate:
            prefix, rest = candidate.split('_', 1)
            if prefix.isdigit() and rest:
                candidate = rest

        candidate = candidate.strip('_- ')
        return candidate or None


def main():
    """命令行接口"""
    import argparse
    
    parser = argparse.ArgumentParser(description='MinIO数据管理工具')
    parser.add_argument('action', choices=['download-dataset', 'upload-results', 'test-connection'],
                       help='操作类型')
    parser.add_argument('--dataset-prefix', type=str,
                       help='MinIO中数据集的前缀路径（用于download-dataset）')
    parser.add_argument('--results-prefix', type=str,
                       help='MinIO中结果的前缀路径（用于upload-results）')
    parser.add_argument('--local-data-dir', type=str, default='/workspace/yolo-world/data',
                       help='本地数据目录')
    parser.add_argument('--local-runs-dir', type=str, default='/workspace/yolo-world/runs',
                       help='本地runs目录')
    
    # MinIO连接参数（也可以通过环境变量设置）
    parser.add_argument('--endpoint', type=str, help='MinIO服务器地址')
    parser.add_argument('--access-key', type=str, help='MinIO访问密钥')
    parser.add_argument('--secret-key', type=str, help='MinIO密钥')
    parser.add_argument('--bucket', type=str, help='MinIO桶名称')
    parser.add_argument('--secure', action='store_true', help='使用HTTPS')
    
    args = parser.parse_args()
    
    try:
        # 初始化MinIO管理器
        manager = MinIOManager(
            endpoint=args.endpoint,
            access_key=args.access_key,
            secret_key=args.secret_key,
            secure=args.secure,
            bucket=args.bucket
        )
        
        # 执行操作
        if args.action == 'test-connection':
            print("\n✓ MinIO连接测试成功！")
            print(f"  服务器: {manager.endpoint}")
            print(f"  桶名称: {manager.bucket}")
            return 0
            
        elif args.action == 'download-dataset':
            if not args.dataset_prefix:
                print("错误: 必须指定 --dataset-prefix")
                return 1
            
            success = manager.download_dataset(args.dataset_prefix, args.local_data_dir)
            return 0 if success else 1
            
        elif args.action == 'upload-results':
            success = manager.upload_training_results(args.local_runs_dir, args.results_prefix)
            return 0 if success else 1
        
    except Exception as e:
        print(f"\n错误: {e}")
        return 1


if __name__ == '__main__':
    sys.exit(main())

