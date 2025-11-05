## FLUX-Controlnet-Inpainting 数据生成与修复管道（类封装版）

本项目提供一条完整的图片修复与数据生成流水线：
- 读取原图并检测文本区域，进行 OCR，生成带文字的检测数据 JSON
- 基于检测框生成掩码图
- 使用 FLUX ControlNet Inpainting 进行修复
- 在修复后的图片上绘制红色框进行可视化

最终会得到以下目录产物：
- `origin_image`：原图
- `mask_layer`：掩码图
- `detection_data`：每张图片的 JSON（包含 bbox 与 text）
- `output_image`：修复后的图片
- `output_image_red_box`：修复后加框可视化图片

# 依赖
pip install diffusers==0.30.2
pip install dghs-imgutils==0.19.0

### 目录与默认路径
- 原图：`/mnt/shared-storage-user/xueyingyi/move/lixueyan/shared/dilab/inpainting/FLUX-Controlnet-Inpainting/origin_image`
- 掩码：`/mnt/shared-storage-user/xueyingyi/move/lixueyan/shared/dilab/inpainting/FLUX-Controlnet-Inpainting/mask_layer`
- 检测数据：`/mnt/shared-storage-user/xueyingyi/move/lixueyan/shared/dilab/inpainting/FLUX-Controlnet-Inpainting/detection_data`
- OCR 可视化：`/mnt/shared-storage-user/xueyingyi/move/lixueyan/shared/dilab/inpainting/FLUX-Controlnet-Inpainting/paligemma_output`
- 修复结果：`/mnt/shared-storage-user/xueyingyi/move/lixueyan/shared/dilab/inpainting/FLUX-Controlnet-Inpainting/output_image`
- 修复结果加框：`/mnt/shared-storage-user/xueyingyi/move/lixueyan/shared/dilab/inpainting/FLUX-Controlnet-Inpainting/output_image_red_box`


## 类与职责

1) `Eimage.EImageProcessor`
- 职责：
  - 使用 YOLO 检测文本框
  - 使用 PaliGemma 进行 OCR，返回每个框的文字
  - 生成 JSON 数据（以 `y1, x1, y2, x2` 顺序存 bbox，并包含 `text`）
- 关键方法：
  - `process_image(filename) -> List[dict]`
  - `write_detection_json(filename, detections) -> str`

2) `yolo_and_mask.MaskGenerator`
- 职责：
  - 根据检测结果生成掩码图
  - 可选：内部使用 YOLO 直接检测并生成掩码（无需 OCR）
- 关键方法：
  - `generate_mask_from_detections(filename, detections) -> str`
  - `write_detection_json(filename, detections) -> str`

3) `main.InpaintingRunner`
- 职责：
  - 加载 FLUX + ControlNet 修复模型
  - 对单张或多张图片进行修复并保存
- 关键方法：
  - `inpaint_image(filename) -> str`
  - `inpaint_all(filenames) -> None`

4) `draw_red_box.RedBoxDrawer`
- 职责：
  - 读取 `detection_data` 中的 JSON
  - 在修复后的图片上绘制红色矩形框
- 关键方法：
  - `draw_for_all() -> None`

5) `pipeline.Pipeline`
- 职责：
  - 统一编排整个流程，按图片串接执行：检测+OCR -> 掩码 -> 修复 -> 画框
  - 支持按图片并行（最大并发可配置）
- 关键方法：
  - `run() -> None`


## 并行策略
- `pipeline.Pipeline(max_workers=1)` 默认开启 1 条线程按图片处理。
- OCR 与修复为重型 GPU 任务，`EImageProcessor` 内部对生成调用上了线程锁，避免多线程同时生成导致冲突。
- 建议根据 GPU 性能与显存调整 `max_workers`。


## 使用方法

1) 运行完整流水线
```bash
python3 /data/move/lixueyan/shared/dilab/inpainting/FLUX-Controlnet-Inpainting/pipeline.py
```

2) 按需调用各类（示例）
```python
from Eimage import EImageProcessor
from yolo_and_mask import MaskGenerator
from main import InpaintingRunner
from draw_red_box import RedBoxDrawer

input_dir = '.../origin_image'
mask_dir = '.../mask_layer'
det_dir = '.../detection_data'
ocr_vis_dir = '.../paligemma_output'
out_dir = '.../output_image'
out_box_dir = '.../output_image_red_box'

det = EImageProcessor(input_dir, ocr_vis_dir, det_dir)
masker = MaskGenerator(input_dir, mask_dir, det_dir)
runner = InpaintingRunner(input_dir, mask_dir, out_dir)
drawer = RedBoxDrawer(det_dir, out_dir, out_box_dir)

filename = 'image_ (2505).jpg'
detections = det.process_image(filename)
det.write_detection_json(filename, detections)
masker.generate_mask_from_detections(filename, detections)
runner.inpaint_image(filename)
drawer.draw_for_all()
```


## 数据格式说明（detection JSON）
每张图片一个 JSON 文件，结构如下：
```json
{
  "oss_path": "base_image/Eimages/<filename>",
  "local_path": "<origin_image 绝对路径>",
  "label": {
    "Emotion Category": "",
    "Emotion Intensity": "",
    "Intention Category": "",
    "Scene or Theme": [],
    "Style Preference": "",
    "Text Content Keywords": []
  },
  "detections": [
    { "bbox": [y1, x1, y2, x2], "text": "..." }
  ]
}
```


## 注意事项
- bbox 顺序固定为 `[startY, startX, endY, endX]`，并按 `startY -> startX -> endY -> endX` 升序排序。
- `pipeline` 会自动确保输出目录存在。
- 若某图片在某步失败，该图片会被跳过并继续处理其他图片。


