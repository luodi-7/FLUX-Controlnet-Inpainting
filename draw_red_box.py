import os
import json
import cv2


DETECTION_DIR = "/mnt/shared-storage-user/xueyingyi/move/lixueyan/shared/dilab/inpainting/FLUX-Controlnet-Inpainting/detection_data"
INPAINT_DIR = "/mnt/shared-storage-user/xueyingyi/move/lixueyan/shared/dilab/inpainting/FLUX-Controlnet-Inpainting/output_image"
OUTPUT_DIR = "/mnt/shared-storage-user/xueyingyi/move/lixueyan/shared/dilab/inpainting/FLUX-Controlnet-Inpainting/output_image_red_box"


class RedBoxDrawer:
    def __init__(self, detection_dir: str, inpaint_dir: str, output_dir: str):
        self.detection_dir = detection_dir
        self.inpaint_dir = inpaint_dir
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def _find_inpaint_image_path(self, basename_without_ext: str) -> str:
        candidates = [
            os.path.join(self.inpaint_dir, basename_without_ext + ext)
            for ext in [".jpg", ".png", ".jpeg", ".webp"]
        ]
        for path in candidates:
            if os.path.exists(path):
                return path
        return ""

    def _draw_boxes_on_image(self, image_path: str, detections: list) -> str:
        image = cv2.imread(image_path)
        if image is None:
            raise RuntimeError(f"Failed to load image: {image_path}")

        height, width = image.shape[:2]
        for det in detections:
            bbox = det.get("bbox", [])
            if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
                continue
            y1, x1, y2, x2 = [int(v) for v in bbox]
            x1 = max(0, min(x1, width - 1))
            x2 = max(0, min(x2, width - 1))
            y1 = max(0, min(y1, height - 1))
            y2 = max(0, min(y2, height - 1))
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 255), thickness=2)
        out_path = os.path.join(self.output_dir, os.path.basename(image_path))
        cv2.imwrite(out_path, image)
        return out_path

    def draw_for_all(self) -> None:
        if not os.path.exists(self.detection_dir):
            print(f"[ERROR] Detection data directory does not exist: {self.detection_dir}")
            return
        json_files = [f for f in os.listdir(self.detection_dir) if f.endswith('.json')]
        print(f"[INFO] Found {len(json_files)} json files.")
        for json_name in json_files:
            json_path = os.path.join(self.detection_dir, json_name)
            try:
                with open(json_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
            except Exception as e:
                print(f"[WARN] Failed to read json {json_name}: {e}")
                continue
            basename_without_ext = os.path.splitext(json_name)[0]
            image_path = self._find_inpaint_image_path(basename_without_ext)
            if not image_path:
                print(f"[WARN] Inpainting image not found for {json_name}")
                continue
            detections = data.get('detections', [])
            out = self._draw_boxes_on_image(image_path, detections)
            print(f"[INFO] Saved boxed image to {out}")


__all__ = ['RedBoxDrawer']


