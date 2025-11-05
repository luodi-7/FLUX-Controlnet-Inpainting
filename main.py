import torch
from diffusers.utils import load_image, check_min_version
from controlnet_flux import FluxControlNetModel
from transformer_flux import FluxTransformer2DModel
from pipeline_flux_controlnet_inpaint import FluxControlNetInpaintingPipeline
import os
from PIL import Image


check_min_version('0.30.2')


class InpaintingRunner:
    def __init__(self,
                 input_dir: str,
                 mask_dir: str,
                 output_dir: str,
                 model_base: str = '/mnt/shared-storage-user/xueyingyi/model/FLUX.1-dev',
                 controlnet_path: str = '/mnt/shared-storage-user/xueyingyi/model/FLUX.1-dev-Controlnet-Inpainting-Beta',
                 device: str = 'cuda',
                 size: tuple = (768, 768),
                 num_inference_steps: int = 25,
                 guidance_scale: float = 3.5,
                 controlnet_conditioning_scale: float = 0.8,
                 true_guidance_scale: float = 7.0,
                 seed: int = 24):
        self.input_dir = input_dir
        self.mask_dir = mask_dir
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

        self.prompt = (
            'natural image, seamless blending, no text, no words, no letters, '
            'no writing, no symbols, no logos, no artificial elements, no characters, no typography, '
            'no signatures, no captions, no inscriptions, no markings, no labels,'
            'only smooth and natural image, no artifacts, no distortions'
        )
        self.negative_prompt = (
            'text, words, letters, writing, symbols, logos, signatures, captions, '
            'inscriptions, markings, labels, characters, typography, artificial elements, '
            'unnatural patterns, distorted objects, low quality, blurry, artifacts, '
            'restoreBackGROUND, restore, text-like patterns, '
            'any text, any words, any letters, any writing, any symbols, leaves '
        )

        self.size = size
        self.num_inference_steps = num_inference_steps
        self.guidance_scale = guidance_scale
        self.controlnet_conditioning_scale = controlnet_conditioning_scale
        self.true_guidance_scale = true_guidance_scale
        self.generator = torch.Generator(device=device).manual_seed(seed)

        controlnet = FluxControlNetModel.from_pretrained(controlnet_path, torch_dtype=torch.bfloat16)
        transformer = FluxTransformer2DModel.from_pretrained(model_base, subfolder='transformer', torch_dtype=torch.bfloat16)
        self.pipe = FluxControlNetInpaintingPipeline.from_pretrained(
            model_base,
            controlnet=controlnet,
            transformer=transformer,
            torch_dtype=torch.bfloat16
        ).to(device)
        self.pipe.transformer.to(torch.bfloat16)
        self.pipe.controlnet.to(torch.bfloat16)

    def inpaint_image(self, filename: str) -> str:
        image_path = os.path.join(self.input_dir, filename)
        mask_path = os.path.join(self.mask_dir, filename)
        output_path = os.path.join(self.output_dir, filename)

        original_image = load_image(image_path).convert('RGB')
        orig_size = original_image.size
        image = original_image.resize(self.size)
        mask = load_image(mask_path).convert('RGB').resize(self.size)

        result = self.pipe(
            prompt=self.prompt,
            height=self.size[1],
            width=self.size[0],
            control_image=image,
            control_mask=mask,
            num_inference_steps=self.num_inference_steps,
            generator=self.generator,
            controlnet_conditioning_scale=self.controlnet_conditioning_scale,
            guidance_scale=self.guidance_scale,
            negative_prompt=self.negative_prompt,
            true_guidance_scale=self.true_guidance_scale
        ).images[0]

        result = result.resize(orig_size, resample=Image.LANCZOS)
        result.save(output_path)
        return output_path

    def inpaint_all(self, filenames: list) -> None:
        for filename in filenames:
            if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif')):
                out = self.inpaint_image(filename)
                print(f'[INFO] Successfully inpainted and saved: {out}')


__all__ = ['InpaintingRunner']