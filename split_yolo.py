import os
import shutil
from sklearn.model_selection import train_test_split

# 参数设置
val_size = 0.1
test_size = 0.2
img_path = '/home/gxl/Programming_Software/Pycharm_FIle/underwater/ultralytics/data/ROUD/image'
label_path = '/home/gxl/Programming_Software/Pycharm_FIle/underwater/ultralytics/data/ROUD/label'
output_dir = '/home/gxl/Programming_Software/Pycharm_FIle/underwater/ultralytics/data'

# 创建目录结构
os.makedirs(f'{output_dir}/images/train', exist_ok=True)
os.makedirs(f'{output_dir}/images/val', exist_ok=True)
os.makedirs(f'{output_dir}/images/test', exist_ok=True)
os.makedirs(f'{output_dir}/labels/train', exist_ok=True)
os.makedirs(f'{output_dir}/labels/val', exist_ok=True)
os.makedirs(f'{output_dir}/labels/test', exist_ok=True)

# 获取所有图片文件
img_files = [f for f in os.listdir(img_path) if f.endswith('.jpg')]

# 划分数据集
train, test = train_test_split(img_files, test_size=test_size, random_state=42)
train, val = train_test_split(train, test_size=val_size/(1-test_size), random_state=42)

# 复制文件到对应目录
for split, files in [('train', train), ('val', val), ('test', test)]:
    for f in files:
        # 复制图片
        shutil.copy(f'{img_path}/{f}', f'{output_dir}/images/{split}/{f}')
        # 复制标签
        label_file = f.replace('.jpg', '.txt')
        shutil.copy(f'{label_path}/{label_file}', f'{output_dir}/labels/{split}/{label_file}')
