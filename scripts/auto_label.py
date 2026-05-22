import argparse
import os
import cv2
import json


def extract_and_label(video_path, classes, output_dir, frame_interval):
    print(f"正在载入视频文件: {video_path}")
    print(f"待检测的目标类别: {classes}")

    os.makedirs(output_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("错误: 无法打开视频文件。")
        return

    frame_count = 0
    saved_count = 0

    print("正在初始化零样本目标检测模型 (Placeholder)...")
    # 实际生产中，可以在此处引入 transformers 库载入 OWL-ViT 或 Grounding DINO。

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # 按指定的帧间隔抽帧
        if frame_count % frame_interval == 0:
            frame_name = f"frame_{frame_count:06d}.jpg"
            frame_path = os.path.join(output_dir, frame_name)
            cv2.imwrite(frame_path, frame)

            # 模拟零样本目标检测器输出的检测框
            # 实际部署时用模型推理结果替换此处
            height, width, _ = frame.shape
            mock_annotations = {
                "frame_id": frame_name,
                "width": width,
                "height": height,
                "annotations": [
                    {
                        "id": 0,
                        "category": classes[0] if classes else "object",
                        "bbox": [int(width * 0.1), int(height * 0.1), int(width * 0.3), int(height * 0.4)],
                        # [x_min, y_min, w, h]
                        "confidence": 0.85,
                        "vlm_verification": {"status": "unverified", "reason": ""},
                        "manual_verification": {"status": "pending"}
                    }
                ]
            }

            # 保存标注结果到 JSON
            json_path = frame_path.replace(".jpg", ".json")
            with open(json_path, 'w', encoding='utf-8') as f:
                json.dump(mock_annotations, f, indent=2, ensure_ascii=False)

            saved_count += 1

        frame_count += 1

    cap.release()
    print(f"完成。共提取并自动标注 {saved_count} 张帧图片，保存在: {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="抽取视频帧并进行初始自动检测")
    parser.add_argument("--video", required=True, help="视频文件路径")
    parser.add_argument("--classes", required=True, help="以逗号分隔的待标注类别名列表")
    parser.add_argument("--output_dir", required=True, help="图片与临时标注 JSON 的保存目录")
    parser.add_argument("--interval", type=int, default=10, help="抽帧间隔")
    args = parser.parse_args()

    class_list = [c.strip() for c in args.classes.split(",")]
    extract_and_label(args.video, class_list, args.output_dir, args.interval)