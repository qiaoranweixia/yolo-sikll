# 标注与校验数据标准格式说明

为防止多节点协同中出现数据协议不一致的问题，本文件定义了管道（Pipeline）中的输入输出格式规范。

## 1. 中间阶段统一 JSON 文件格式

每个导出的视频图像帧均对应一个同名的 `.json` 属性文件。例如：对于 `frame_000001.jpg`，关联对应的是 `frame_000001.json`。

其结构树如下：

```json
{
  "frame_id": "frame_000001.jpg",
  "width": 1920,
  "height": 1080,
  "annotations": [
    {
      "id": 0,
      "category": "vehicle",
      "bbox": [150, 200, 300, 150], 
      "confidence": 0.88,
      "vlm_verification": {
        "status": "approved", 
        "reason": "VLM 确认裁剪框包含 vehicle，边缘贴合良好。"
      },
      "manual_verification": {
        "status": "approved"
      }
    }
  ]
}