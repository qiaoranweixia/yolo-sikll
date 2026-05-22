import argparse
import os
import json
import shutil
import cv2
from sklearn.model_selection import train_test_split


def export_pipeline(dataset_dir, output_dir, val_size):
    print(f"正在扫描并通过合法验证的标注: {dataset_dir}")

    # 建立 YOLO 规范目录结构
    for split in ['train', 'val']:
        os.makedirs(os.path.join(output_dir, 'images', split), exist_ok=True)
        os.makedirs(os.path.join(output_dir, 'labels', split), exist_ok=True)

    valid_data_pairs = []
    all_categories = set()

    # 收集已验证的文件信息
    for file_name in os.listdir(dataset_dir):
        if file_name.endswith(".json"):
            json_path = os.path.join(dataset_dir, file_name)
            img_path = os.path.join(dataset_dir, file_name.replace(".json", ".jpg"))

            if not os.path.exists(img_path):
                continue

            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            approved_annotations = []
            for ann in data.get("annotations", []):
                is_vlm_ok = ann.get("vlm_verification", {}).get("status") == "approved"
                is_manual_ok = ann.get("manual_verification", {}).get("status") == "approved"

                # 只有 VLM 或者人工核验通过的框才保留
                if is_vlm_ok or is_manual_ok:
                    approved_annotations.append(ann)
                    all_categories.add(ann["category"])

            if approved_annotations:
                valid_data_pairs.append((img_path, approved_annotations))

    if not valid_data_pairs:
        print("警告: 没有发现任何通过审核的有效标注，导出终止。")
        return

    # 构建唯一的类索引
    class_list = sorted(list(all_categories))
    class_to_id = {name: idx for idx, name in enumerate(class_list)}

    # 划分训练/验证集
    train_pairs, val_pairs = train_test_split(valid_data_pairs, test_size=val_size, random_state=42)

    def save_split_data(pairs, split_name):
        for img_path, annotations in pairs:
            # 读取图片获取准确的宽和高
            img = cv2.imread(img_path)
            if img is None:
                continue
            h_img, w_img, _ = img.shape

            # 拷贝图片到对应文件夹
            shutil.copy(img_path, os.path.join(output_dir, 'images', split_name, os.path.basename(img_path)))

            # 编写对应的 YOLO txt label 文件
            txt_name = os.path.basename(img_path).replace(".jpg", ".txt")
            txt_path = os.path.join(output_dir, 'labels', split_name, txt_name)

            with open(txt_path, 'w', encoding='utf-8') as lf:
                for ann in annotations:
                    cat = ann["category"]
                    class_id = class_to_id[cat]

                    # 归一化转换
                    x, y, w, h = ann["bbox"]
                    x_center = (x + w / 2.0) / w_img
                    y_center = (y + h / 2.0) / h_img
                    w_norm = w / w_img
                    h_norm = h / h_img

                    lf.write(f"{class_id} {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}\n")

    save_split_data(train_pairs, 'train')
    save_split_data(val_pairs, 'val')

    # 写入 YOLO 需要的数据集描述配置文件 dataset.yaml
    yaml_path = os.path.join(output_dir, "dataset.yaml")
    with open(yaml_path, 'w', encoding='utf-8') as yf:
        yf.write(f"path: {os.path.abspath(output_dir)}\n")
        yf.write("train: images/train\n")
        yf.write("val: images/val\n\n")
        yf.write("names:\n")
        for idx, name in enumerate(class_list):
            yf.write(f"  {idx}: {name}\n")

    print(f"数据导出成功！训练集数: {len(train_pairs)}，验证集数: {len(val_pairs)}。")
    print(f"数据集配置文件写入到了: {yaml_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="转换清洗后的标注为标准 YOLO 数据格式")
    parser.add_argument("--dataset_dir", required=True, help="包含 JSON 和图片的原数据集路径")
    parser.add_argument("--output_dir", required=True, help="生成的 YOLO 数据集输出路径")
    parser.add_argument("--val_size", type=float, default=0.2, help="验证集划分比例")
    args = parser.parse_args()
    export_pipeline(args.dataset_dir, args.output_dir, args.val_size)