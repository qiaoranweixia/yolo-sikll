import argparse
import os
import json
import cv2


def crop_and_verify_with_vlm(image_path, bbox, category):
    # 读取原始图片并进行裁剪，以便降低 VLM 输入的分辨率压力并提升小目标识别度
    img = cv2.imread(image_path)
    if img is None:
        return "flagged", "无法加载图像"

    img_h, img_w, _ = img.shape
    x, y, w, h = map(int, bbox)

    # 限制边界防止越界
    x_min, y_min = max(0, x), max(0, y)
    x_max, y_max = min(img_w, x + w), min(img_h, y + h)

    crop = img[y_min:y_max, x_min:x_max]

    # 提示: 在此接入你的大模型 API 服务 (例如 OpenAI API)
    # 传参时可将 crop 转换为 base64 图像，询问: "这张局部图内是否含有 [category]? 请回答 'yes' 或 'no'"。

    # 以下为逻辑模拟：默认对高置信度的框进行自动通过
    # 实际应用中替换为 API 真实返回
    vlm_result = "yes"

    if vlm_result.lower() == "yes":
        return "approved", "VLM 判定分类正确"
    else:
        return "flagged", "VLM 认为此处不含有对应物体"


def process_verification(input_dir, output_dir):
    print(f"正在读取未验证的标注数据: {input_dir}")
    os.makedirs(output_dir, exist_ok=True)

    for file_name in os.listdir(input_dir):
        if file_name.endswith(".json"):
            json_path = os.path.join(input_dir, file_name)
            img_path = os.path.join(input_dir, file_name.replace(".json", ".jpg"))

            if not os.path.exists(img_path):
                continue

            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            # 对每一个检测框执行大模型裁剪预审
            for ann in data.get("annotations", []):
                bbox = ann["bbox"]
                category = ann["category"]

                status, reason = crop_and_verify_with_vlm(img_path, bbox, category)
                ann["vlm_verification"] = {
                    "status": status,
                    "reason": reason
                }

            # 保存带有审核印记的新 JSON
            output_json_path = os.path.join(output_dir, file_name)
            # 复制原图片到新目录下
            shutil_img_path = os.path.join(output_dir, file_name.replace(".json", ".jpg"))
            import shutil
            shutil.copy(img_path, shutil_img_path)

            with open(output_json_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)

    print(f"VLM 自动审查阶段结束。结果已导出至: {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="利用视觉模型对检测框进行裁剪分类预审")
    parser.add_argument("--input_dir", required=True, help="原始标注及帧图片的存储目录")
    parser.add_argument("--output_dir", required=True, help="VLM 预审通过后的数据存储目录")
    args = parser.parse_args()
    process_verification(args.input_dir, args.output_dir)