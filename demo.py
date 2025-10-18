from ultralytics import YOLO
import os

if __name__ == '__main__':

    model = YOLO('/home/gxl/Programming_Software/Pycharm_FIle/underwater/ultralytics/runs/detect/train/weights/best.pt')

    # model.set_classes(["echinus"])

    results = model.predict(r'/home/gxl/Programming_Software/Pycharm_FIle/underwater/ultralytics/data/images/test/000001.jpg')

    # results[0].show()
    save_dir = '/home/gxl/Programming_Software/Pycharm_FIle/underwater/ultralytics/runs/detect/predict3'
    os.makedirs(save_dir, exist_ok=True)

    # 保存结果，确保文件路径包含扩展名
    save_path = os.path.join(save_dir, '1.jpg')  # 这里可以更改文件名和扩展名
    results[0].save(save_path)