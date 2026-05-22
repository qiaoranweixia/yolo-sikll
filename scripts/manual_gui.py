import argparse
import os
import json
import cv2
import gradio as gr


def launch_gui(dataset_dir):
    # 筛选包含标注的 JSON 文件
    json_files = [f for f in os.listdir(dataset_dir) if f.endswith(".json")]
    json_files.sort()

    if not json_files:
        print(f"在目录 {dataset_dir} 下未发现 JSON 标注文件。")
        return

    def get_frame_visualization(index):
        if index < 0 or index >= len(json_files):
            return "文件索引超出范围", None

        json_file = json_files[index]
        json_path = os.path.join(dataset_dir, json_file)
        img_path = os.path.join(dataset_dir, json_file.replace(".json", ".jpg"))

        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        img = cv2.imread(img_path)
        if img is None:
            return f"无法读取图片: {img_path}", None

        # 绘制检测框和审核状态
        for ann in data.get("annotations", []):
            x, y, w, h = map(int, ann["bbox"])
            category = ann["category"]
            vlm_status = ann.get("vlm_verification", {}).get("status", "unknown")
            manual_status = ann.get("manual_verification", {}).get("status", "pending")

            # 标注框颜色：绿色代表人工已审核，黄色代表仅 VLM 审核，红色代表存疑
            color = (0, 255, 0) if manual_status == "approved" else (0, 255, 255) if vlm_status == "approved" else (
            0, 0, 255)

            cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)
            label_text = f"{category} | VLM:{vlm_status} | Man:{manual_status}"
            cv2.putText(img, label_text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        return f"当前文件 [{index + 1}/{len(json_files)}]: {json_file}", cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def mark_as_approved(index):
        json_file = json_files[index]
        json_path = os.path.join(dataset_dir, json_file)

        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        # 更新人工核验标志
        for ann in data.get("annotations", []):
            ann["manual_verification"]["status"] = "approved"

        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        # 自动跳转到下一张
        next_index = min(index + 1, len(json_files) - 1)
        return next_index

    # 搭建 Web 界面布局
    with gr.Blocks(title="人工微调与验证面板") as demo:
        gr.Markdown("# 视频自动标注 - 人工双重校验面板")
        gr.Markdown("对自动标注结果进行人工介入。黄色和绿色的框属于合法样本，标注框若存在严重偏差，请不要点击确认。")

        with gr.Row():
            file_info = gr.Textbox(label="文件状态", interactive=False)
            image_output = gr.Image(label="标注渲染图")

        with gr.Row():
            current_index = gr.State(value=0)
            btn_prev = gr.Button("上一张")
            btn_approve = gr.Button("确认正确 (并载入下一张)", variant="primary")
            btn_next = gr.Button("跳过/下一张")

        # 页面加载与事件驱动逻辑
        demo.load(fn=get_frame_visualization, inputs=current_index, outputs=[file_info, image_output])

        btn_next.click(
            fn=lambda idx: min(idx + 1, len(json_files) - 1),
            inputs=current_index,
            outputs=current_index
        ).then(fn=get_frame_visualization, inputs=current_index, outputs=[file_info, image_output])

        btn_prev.click(
            fn=lambda idx: max(idx - 1, 0),
            inputs=current_index,
            outputs=current_index
        ).then(fn=get_frame_visualization, inputs=current_index, outputs=[file_info, image_output])

        btn_approve.click(
            fn=mark_as_approved,
            inputs=current_index,
            outputs=current_index
        ).then(fn=get_frame_visualization, inputs=current_index, outputs=[file_info, image_output])

    demo.launch()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="人工交互式微调审查界面")
    parser.add_argument("--dataset_dir", required=True, help="待校验的数据文件夹目录")
    args = parser.parse_args()
    launch_gui(args.dataset_dir)