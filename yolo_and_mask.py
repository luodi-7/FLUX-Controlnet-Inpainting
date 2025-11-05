from imgutils.generic import YOLOModel
import cv2
import os
import numpy as np
import json


class MaskGenerator:
    def __init__(self,
                 input_dir: str,
                 mask_dir: str,
                 detection_data_dir: str,
                 yolo_model_path: str = '/mnt/shared-storage-user/xueyingyi/model/anime_textblock_detection_test',
                 iou_threshold: float = 0.35,
                 conf_threshold: float = 0.3):
        self.input_dir = input_dir
        self.mask_dir = mask_dir
        self.detection_data_dir = detection_data_dir
        os.makedirs(self.mask_dir, exist_ok=True)
        os.makedirs(self.detection_data_dir, exist_ok=True)

        self.model = YOLOModel(yolo_model_path)
        self.iou_threshold = iou_threshold
        self.conf_threshold = conf_threshold

    def _create_mask_from_boxes(self, image, detections_yxyx: list) -> np.ndarray:
        H, W = image.shape[:2]
        mask = np.zeros((H, W), dtype=np.uint8)
        for det in detections_yxyx:
            bbox = det['bbox'] if isinstance(det, dict) else det
            if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
                continue
            y1, x1, y2, x2 = [int(v) for v in bbox]
            mask[y1:y2, x1:x2] = 255
        return mask

    def generate_mask_with_model(self, filename: str) -> np.ndarray:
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
        # convert model detections (x1,y1,x2,y2) -> y,x,y,x
        detections_yxyx = [{'bbox': [d[0][1], d[0][0], d[0][3], d[0][2]]} for d in detections]
        return self._create_mask_from_boxes(image, detections_yxyx)

    def generate_mask_from_detections(self, filename: str, detections_yxyx: list) -> str:
        input_path = os.path.join(self.input_dir, filename)
        mask_path = os.path.join(self.mask_dir, filename)
        image = cv2.imread(input_path)
        if image is None:
            raise RuntimeError(f'Failed to load image: {input_path}')
        mask = self._create_mask_from_boxes(image, detections_yxyx)
        cv2.imwrite(mask_path, mask)
        return mask_path

    def write_detection_json(self, filename: str, detections_yxyx_with_text: list) -> str:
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
            'detections': detections_yxyx_with_text
        }
        json_filename = os.path.splitext(filename)[0] + '.json'
        json_path = os.path.join(self.detection_data_dir, json_filename)
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(json_data, f, ensure_ascii=False, indent=4)
        return json_path


__all__ = ['MaskGenerator']