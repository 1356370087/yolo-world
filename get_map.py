from ultralytics import YOLO
import warnings
warnings.filterwarnings('ignore')

def val():
    """
    进行模型精度检测
    计算 mAP@0.5 和 mAP@0.5:0.95 等指标
    """
    print("="*80)
    print("开始模型精度评估 (Model Validation)")
    print("="*80)
    
    # 配置参数
    model_path = "/home/zhz/workspace/python/yolo-world/runs/detect/train/weights/best.pt"
    data_yaml = "/home/zhz/workspace/python/yolo-world/data/military/data.yaml"
    batch_size = 16
    img_size = 640
    device = 1
    workers = 8
    
    print(f"\n模型路径: {model_path}")
    print(f"数据配置: {data_yaml}")
    print(f"批量大小: {batch_size}")
    print(f"图像尺寸: {img_size}")
    print(f"设备编号: {device}")
    print(f"工作线程: {workers}")
    print("\n" + "-"*80)
    
    # 加载模型
    print("\n正在加载模型...")
    model = YOLO(model_path)
    print("模型加载完成!")
    
    # 进行验证
    print("\n开始验证集评估...\n")
    metrics = model.val(
        data=data_yaml, 
        batch=batch_size, 
        imgsz=img_size, 
        device=device, 
        workers=workers
    )
    
    # 输出精度总结
    print("\n" + "="*80)
    print("精度评估结果总结 (Validation Results Summary)")
    print("="*80)
    
    # 获取关键指标
    if hasattr(metrics, 'box'):
        box_metrics = metrics.box
        print(f"\n类别数量: {box_metrics.nc}")
        print(f"\n所有类别平均精度 (All Classes Average):")
        print(f"  mAP@0.5      = {box_metrics.map50:.4f}")
        print(f"  mAP@0.5:0.95 = {box_metrics.map:.4f}")
        print(f"  Precision    = {box_metrics.mp:.4f}")
        print(f"  Recall       = {box_metrics.mr:.4f}")
        
        # 按类别显示
        if hasattr(box_metrics, 'ap_class_index') and len(box_metrics.ap_class_index) > 0:
            print(f"\n各类别精度 (Per-Class Results):")
            print("-"*80)
            print(f"{'类别ID':<10} {'mAP@0.5':<12} {'mAP@0.5:0.95':<15} {'Precision':<12} {'Recall':<12}")
            print("-"*80)
            
            for idx, class_id in enumerate(box_metrics.ap_class_index):
                map50 = box_metrics.ap50[idx] if hasattr(box_metrics, 'ap50') and idx < len(box_metrics.ap50) else 0
                map_val = box_metrics.ap[idx] if hasattr(box_metrics, 'ap') and idx < len(box_metrics.ap) else 0
                precision = box_metrics.p[idx] if hasattr(box_metrics, 'p') and idx < len(box_metrics.p) else 0
                recall = box_metrics.r[idx] if hasattr(box_metrics, 'r') and idx < len(box_metrics.r) else 0
                
                print(f"{int(class_id):<10} {map50:<12.4f} {map_val:<15.4f} {precision:<12.4f} {recall:<12.4f}")
    else:
        print("\n注意: 未能获取详细的精度指标")
    
    print("\n" + "="*80)
    print("精度评估完成!")
    print("="*80 + "\n")
    
    return metrics

if __name__=="__main__":
    val()

