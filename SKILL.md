```
---
name: video-auto-label-train
description: 自动提取视频帧并进行零样本标注，支持利用视觉大模型（VLM）与人工界面进行双重校验，最终导出为标准的 YOLO 格式训练目标检测模型，并执行视频流实时推理。适用于需要从原始视频制作目标检测数据集并训练专属模型的场景。
compatibility: 需要 Python 3.9+，PyTorch，OpenCV，Ultralytics (YOLO)。推荐配备 GPU 算力以进行模型训练。
---

# 视频自动标注、校验与模型训练管线

本技能提供了一套从原始视频到训练出专属目标检测模型的完整闭环工具链。通过结合自动化算法、视觉大模型（VLM）分类校验以及轻量化人工微调，确保数据集质量。

## 核心工作流

1. **自动标注 (`scripts/auto_label.py`)**：从视频中等间隔抽帧，使用零样本检测算法自动生成初始标注框（Bounding Box）。
2. **双重校验**：
   - **VLM 预审 (`scripts/verify_vlm.py`)**：对生成的标注框进行裁剪，由视觉大模型（如 GPT-4o-mini 或本地 VLM）快速审查分类准确度。
   - **人工微调界面 (`scripts/manual_gui.py`)**：通过可视化 Web 界面，由人工对 VLM 标记存疑或高价值的画面进行微调修正。
3. **数据集导出 (`scripts/export.py`)**：将通过审核的 JSON 标注格式转换为标准 YOLO 归一化文本格式，并按比例划分训练集与验证集。
4. **模型训练 (`scripts/train_yolo.py`)**：利用导出的数据集训练 YOLO 系列（v8/v11）检测模型。
5. **实时推理 (`scripts/inference.py`)**：使用多线程技术对视频文件、摄像头或 RTSP 流进行流畅的实时检测。

---

## 执行步骤说明

### 步骤 1：抽取视频帧并生成初始标注
执行以下命令，提取视频中的关键帧并生成包含检测框的临时 JSON 描述文件。

python scripts/auto_label.py --video path/to/video.mp4 --classes "person, vehicle" --output_dir ./workspace/raw_labels
```

### 步骤 2：使用大模型（VLM）自动审核

通过局部裁剪算法，让大模型评估初始标注的分类是否正确，标记可能存在的错误检测。



```
python scripts/verify_vlm.py --input_dir ./workspace/raw_labels --output_dir ./workspace/vlm_verified
```

### 步骤 3：人工可视化微调

启动轻量化 Gradio 界面，快速审查、修改检测框并保存。





```
python scripts/manual_gui.py --dataset_dir ./workspace/vlm_verified
```

### 步骤 4：数据导出与格式化

剔除未通过审核的样本，生成用于 YOLO 训练的文件夹结构与 .txt 标签。



```
python scripts/export.py --dataset_dir ./workspace/vlm_verified --output_dir ./workspace/yolo_dataset --val_size 0.2
```

### 步骤 5：模型训练

利用导出的数据集启动 YOLO 模型训练。



```
python scripts/train_yolo.py --data ./workspace/yolo_dataset/dataset.yaml --epochs 50 --imgsz 640 --model yolov8n.pt
```

### 步骤 6：实时部署与视频流推理

运行实时检测脚本，验证模型在实际视频流中的表现。



```
python scripts/inference.py --weights runs/detect/train/weights/best.pt --source 0
```