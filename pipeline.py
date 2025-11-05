import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict

from Eimage import EImageProcessor
from yolo_and_mask import MaskGenerator
from main import InpaintingRunner
from draw_red_box import RedBoxDrawer


class Pipeline:
    def __init__(self,
                 input_dir: str = '/mnt/shared-storage-user/xueyingyi/move/lixueyan/shared/dilab/inpainting/FLUX-Controlnet-Inpainting/origin_image',
                 mask_dir: str = '/mnt/shared-storage-user/xueyingyi/move/lixueyan/shared/dilab/inpainting/FLUX-Controlnet-Inpainting/mask_layer',
                 detection_data_dir: str = '/mnt/shared-storage-user/xueyingyi/move/lixueyan/shared/dilab/inpainting/FLUX-Controlnet-Inpainting/detection_data',
                 ocr_vis_dir: str = '/mnt/shared-storage-user/xueyingyi/move/lixueyan/shared/dilab/inpainting/FLUX-Controlnet-Inpainting/paligemma_output',
                 inpaint_output_dir: str = '/mnt/shared-storage-user/xueyingyi/move/lixueyan/shared/dilab/inpainting/FLUX-Controlnet-Inpainting/output_image',
                 boxed_output_dir: str = '/mnt/shared-storage-user/xueyingyi/move/lixueyan/shared/dilab/inpainting/FLUX-Controlnet-Inpainting/output_image_red_box',
                 max_workers: int = 1):
        self.input_dir = input_dir
        self.mask_dir = mask_dir
        self.detection_data_dir = detection_data_dir
        self.ocr_vis_dir = ocr_vis_dir
        self.inpaint_output_dir = inpaint_output_dir
        self.boxed_output_dir = boxed_output_dir
        self.max_workers = max_workers

        self.detector = EImageProcessor(
            input_dir=self.input_dir,
            detection_data_dir=self.detection_data_dir,
        )
        self.masker = MaskGenerator(
            input_dir=self.input_dir,
            mask_dir=self.mask_dir,
            detection_data_dir=self.detection_data_dir,
        )
        self.inpainter = InpaintingRunner(
            input_dir=self.input_dir,
            mask_dir=self.mask_dir,
            output_dir=self.inpaint_output_dir,
        )
        self.drawer = RedBoxDrawer(
            detection_dir=self.detection_data_dir,
            inpaint_dir=self.inpaint_output_dir,
            output_dir=self.boxed_output_dir,
        )

    def _list_images(self) -> List[str]:
        files = [f for f in os.listdir(self.input_dir) if f.lower().endswith('.jpg')]
        files = [f for f in files if '_0' not in f and '_1' not in f and '_2' not in f]
        return files

    def _process_one(self, filename: str) -> Dict[str, str]:
        # Step 1: detect + OCR
        detections = self.detector.process_image(filename)
        json_path = self.detector.write_detection_json(filename, detections)

        # Step 2: mask from detections
        self.masker.generate_mask_from_detections(filename, detections)

        # Step 3: inpaint
        out_path = self.inpainter.inpaint_image(filename)

        # Step 4: draw boxes
        # Drawer reads detection JSON from disk; ensure that is already written
        # but here we can draw only for this file by directly calling internal methods if needed.
        # Simpler: call draw_for_all at the end for all files; here do nothing.
        return {
            'json': json_path,
            'inpaint': out_path
        }

    def run(self) -> None:
        filenames = self._list_images()
        print(f'[INFO] Found {len(filenames)} images to process.')
        futures = []
        future_to_name = {}
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            for name in filenames:
                fut = executor.submit(self._process_one, name)
                futures.append(fut)
                future_to_name[fut] = name
            for fut in as_completed(futures):
                try:
                    res = fut.result()
                    print(f"[DONE] json={res['json']} inpaint={res['inpaint']}")
                except Exception as e:
                    name = future_to_name.get(fut, 'unknown')
                    print(f"[ERROR] Pipeline failed for file '{name}': {e}")

        # Step 5: draw boxes for all (idempotent)
        self.drawer.draw_for_all()


if __name__ == '__main__':
    Pipeline().run()


