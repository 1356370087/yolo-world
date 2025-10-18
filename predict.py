import os
from ultralytics import YOLOWorld
from pathlib import Path

def process_images(input_folder, output_folder, model):
    """
    遍历输入文件夹中的图片，进行预测并保存结果到输出文件夹
    """
    # 创建输出文件夹（如果不存在）
    Path(output_folder).mkdir(parents=True, exist_ok=True)

    # 遍历输入文件夹中的所有图片
    for image_name in os.listdir(input_folder):
        image_path = os.path.join(input_folder, image_name)

        # 检查是否是图片文件（可以根据文件扩展名进行筛选）
        if image_name.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
            # 执行预测
            results = model.predict(image_path)

            # 生成保存路径
            output_path = os.path.join(output_folder, image_name)

            # 保存预测结果
            results[0].save(output_path)

            print(f"Processed {image_name} and saved result to {output_path}")

def main():
    # 初始化YOLO-World模型
    model = YOLOWorld("/home/gxl/Programming_Software/Pycharm_FIle/underwater/ultralytics/runs/detect/train/weights/best.pt")  # 或者选择 yolov8m/l-world.pt

    # 指定图片输入和输出文件夹
    input_folder = '/home/gxl/Programming_Software/Pycharm_FIle/underwater/ultralytics/runs/detect/predict4'  # 输入文件夹
    output_folder = '/home/gxl/Programming_Software/Pycharm_FIle/underwater/ultralytics/runs/detect/predict4/out_put'  # 输出文件夹

    # 调用图片处理函数
    process_images(input_folder, output_folder, model)

if __name__ == "__main__":
    main()
