from imgutils.generic import YOLOModel
from PIL import Image
import cv2
import os
import json
import numpy as np
from transformers import AutoProcessor, PaliGemmaForConditionalGeneration
import torch
import threading


class EImageProcessor:
    def __init__(self,
                 input_dir: str,
                 detection_data_dir: str,
                 yolo_model_path: str = '/mnt/shared-storage-user/xueyingyi/model/anime_textblock_detection_test',
                 paligemma_model_id: str = '/mnt/shared-storage-user/xueyingyi/model/paligemma-3b-mix-224',
                 iou_threshold: float = 0.35,
                 conf_threshold: float = 0.3,
                 max_workers: int = 1):
        self.input_dir = input_dir
        self.detection_data_dir = detection_data_dir
        os.makedirs(self.detection_data_dir, exist_ok=True)

        self.model = YOLOModel(yolo_model_path)
        self.iou_threshold = iou_threshold
        self.conf_threshold = conf_threshold

        self.paligemma_model_id = paligemma_model_id
        self.device = 'cuda:0'
        self.dtype = torch.bfloat16
        self.paligemma_model = PaliGemmaForConditionalGeneration.from_pretrained(
            paligemma_model_id,
            torch_dtype=self.dtype,
            device_map=self.device,
            revision='bfloat16'
        ).eval()
        self.processor = AutoProcessor.from_pretrained(paligemma_model_id)
        self._gen_lock = threading.Lock()

    def _recognize_text(self, pil_image: Image.Image) -> str:
        if pil_image.mode != 'RGB':
            pil_image = pil_image.convert('RGB')
        # 按模型要求在文本前加入 <image> token
        prompt = '<image> text reading'
        model_inputs = self.processor(text=prompt, images=pil_image, return_tensors='pt').to(self.paligemma_model.device)
        input_len = model_inputs['input_ids'].shape[-1]
        with torch.inference_mode():
            # 上锁以避免并发生成冲突
            with self._gen_lock:
                output_ids = self.paligemma_model.generate(**model_inputs, max_new_tokens=100, do_sample=False)
        seq = output_ids[0]
        # 防御：若长度未增长则不切片，避免越界
        if seq.shape[0] > input_len:
            seq = seq[input_len:]
        try:
            decoded = self.processor.decode(seq, skip_special_tokens=True)
        except Exception:
            decoded = ''
        return decoded

    def process_image(self, filename: str) -> list:
        input_path = os.path.join(self.input_dir, filename)
        detections = self.model.predict(
            input_path,
            model_name='y1_735k_bs512_s_yv11',
            iou_threshold=self.iou_threshold,
            conf_threshold=self.conf_threshold
        )

        image = cv2.imread(input_path)
        if image is None:
            raise RuntimeError(f'Failed to load image: {input_path}')

        orig = image.copy()
        blurred_image = cv2.GaussianBlur(orig, (89, 89), 0)

        detection_info = []
        H, W = image.shape[:2]
        for det in detections:
            (startX, startY, endX, endY) = det[0]
            # 坐标裁剪到图像边界
            x1 = max(0, min(int(startX), W - 1))
            y1 = max(0, min(int(startY), H - 1))
            x2 = max(0, min(int(endX), W - 1))
            y2 = max(0, min(int(endY), H - 1))
            # 跳过无效或零面积框
            if x2 <= x1 or y2 <= y1:
                continue
            # 模糊可视化处理（不保存成文件，仅用于生成 mask 视觉一致性）
            orig[y1:y2, x1:x2] = blurred_image[y1:y2, x1:x2]
            # OCR 识别
            crop_np = image[y1:y2, x1:x2]
            try:
                cropped_image = Image.fromarray(crop_np)
                recognized_text = self._recognize_text(cropped_image)
            except Exception:
                recognized_text = ''
            detection_info.append({
                'bbox': [int(y1), int(x1), int(y2), int(x2)],
                'text': recognized_text
            })

        detection_info.sort(key=lambda d: (int(d['bbox'][0]), int(d['bbox'][1]), int(d['bbox'][2]), int(d['bbox'][3])))

        return detection_info

    def write_detection_json(self, filename: str, detections: list) -> str:
        json_data = {
            'oss_path': f"base_image/Eimages/{filename}",
            'local_path': os.path.join(self.input_dir, filename),
            'label': {
                'Emotion Category': '',
                'Emotion Intensity': '',
                'Intention Category': '',
                'Scene or Theme': [],
                'Style Preference': '',
                'Text Content Keywords': []
            },
            'detections': detections
        }
        json_filename = os.path.splitext(filename)[0] + '.json'
        json_path = os.path.join(self.detection_data_dir, json_filename)
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(json_data, f, ensure_ascii=False, indent=4)
        return json_path


__all__ = ['EImageProcessor']
