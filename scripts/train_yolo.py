import argparse
from ultralytics import YOLO


def start_training(data_yaml_path, epochs, imgsz, base_model):
    print("-----------------------------------------")
    print(f" 正在加载基础模型权重: {base_model}")
    print(f" 数据配置文件: {data_yaml_path}")
    print(f" 训练周期 (Epochs): {epochs} | 图像分辨率: {imgsz}")
    print("-----------------------------------------")

    # 载入 YOLO 模型
    model = YOLO(base_model)

    # 执行多卡/单卡自适应加速训练
    model.train(
        data=data_yaml_path,
        epochs=epochs,
        imgsz=imgsz,
        device=0,  # 默认使用第一块 GPU 进行加速，若无 GPU 可设为 'cpu'
        workers=8
    )
    print("模型训练已顺利结束。请前往 runs/detect 目录查看性能评估与最优权重。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="训练 YOLO 检测网络模型")
    parser.add_argument("--data", required=True, help="dataset.yaml 的路径")
    parser.add_argument("--epochs", type=int, default=50, help="训练迭代的总周期数")
    parser.add_argument("--imgsz", type=int, default=640, help="网络输入层图像大小")
    parser.add_argument("--model", default="yolov8n.pt", help="预训练基础模型名称或路径")
    args = parser.parse_args()

    start_training(args.data, args.epochs, args.imgsz, args.model)