import torch
from diffusers.utils import load_image, check_min_version
from controlnet_flux import FluxControlNetModel
from transformer_flux import FluxTransformer2DModel
from pipeline_flux_controlnet_inpaint import FluxControlNetInpaintingPipeline
import os
import numpy as np
import torch
import torchvision.transforms as T

from PIL import Image
from torchvision.transforms.functional import InterpolationMode
from transformers import AutoModel, AutoTokenizer

from transformers import AutoModel, AutoTokenizer
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

def build_transform(input_size):
    MEAN, STD = IMAGENET_MEAN, IMAGENET_STD
    transform = T.Compose([
        T.Lambda(lambda img: img.convert('RGB') if img.mode != 'RGB' else img),
        T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=MEAN, std=STD)
    ])
    return transform

def find_closest_aspect_ratio(aspect_ratio, target_ratios, width, height, image_size):
    best_ratio_diff = float('inf')
    best_ratio = (1, 1)
    area = width * height
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff:
            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio
    return best_ratio

def dynamic_preprocess(image, min_num=1, max_num=12, image_size=448, use_thumbnail=False):
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height

    # calculate the existing image aspect ratio
    target_ratios = set(
        (i, j) for n in range(min_num, max_num + 1) for i in range(1, n + 1) for j in range(1, n + 1) if
        i * j <= max_num and i * j >= min_num)
    target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])

    # find the closest aspect ratio to the target
    target_aspect_ratio = find_closest_aspect_ratio(
        aspect_ratio, target_ratios, orig_width, orig_height, image_size)

    # calculate the target width and height
    target_width = image_size * target_aspect_ratio[0]
    target_height = image_size * target_aspect_ratio[1]
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]

    # resize the image
    resized_img = image.resize((target_width, target_height))
    processed_images = []
    for i in range(blocks):
        box = (
            (i % (target_width // image_size)) * image_size,
            (i // (target_width // image_size)) * image_size,
            ((i % (target_width // image_size)) + 1) * image_size,
            ((i // (target_width // image_size)) + 1) * image_size
        )
        # split the image
        split_img = resized_img.crop(box)
        processed_images.append(split_img)
    assert len(processed_images) == blocks
    if use_thumbnail and len(processed_images) != 1:
        thumbnail_img = image.resize((image_size, image_size))
        processed_images.append(thumbnail_img)
    return processed_images


def load_image_vlm(image_file, input_size=448, max_num=12):
    image = Image.open(image_file).convert('RGB')
    transform = build_transform(input_size=input_size)
    images = dynamic_preprocess(image, image_size=input_size, use_thumbnail=True, max_num=max_num)
    print(f"Processed {len(images)} blocks for image {image_file}")
    pixel_values = [transform(image) for image in images]
    pixel_values = torch.stack(pixel_values)
    return pixel_values


# 检查 diffusers 版本
check_min_version("0.30.2")

# 定义输入和输出目录
input_dir = "/mnt/afs/xueyingyi/image_vague/image"  # 图片目录
mask_dir = "/mnt/afs/xueyingyi/image_vague/mask_demo"  # 掩码图片目录
output_dir = "/mnt/afs/xueyingyi/image_vague/Eimage_inpainting"  # 修复后图片保存目录

# 确保输出目录存在
os.makedirs(output_dir, exist_ok=True)

# 定义修复提示的负向提示词
negative_prompt = (
    "text, words, letters, writing, symbols, logos, signatures, captions, "
    "inscriptions, markings, labels, characters, typography, artificial elements, "
    "unnatural patterns, distorted objects, low quality, blurry, artifacts, "
    "restoreBackGROUND, restore, text-like patterns, "
    "any text, any words, any letters, any writing, any symbols, leaves "
)

# 加载 VLM 模型和分词器
vlm_path = '/mnt/afs/share/InternVL25-4B/'
vlm_model = AutoModel.from_pretrained(
    vlm_path,
    torch_dtype=torch.bfloat16,
    low_cpu_mem_usage=True,
    trust_remote_code=True).eval().cuda()
vlm_tokenizer = AutoTokenizer.from_pretrained(vlm_path, trust_remote_code=True, use_fast=False)

# 构建修复管道
controlnet = FluxControlNetModel.from_pretrained(
    "alimama-creative/FLUX.1-dev-Controlnet-Inpainting-Beta", 
    torch_dtype=torch.bfloat16
)
transformer = FluxTransformer2DModel.from_pretrained(
    "black-forest-labs/FLUX.1-dev", 
    subfolder='transformer', 
    torch_dtype=torch.bfloat16
)
pipe = FluxControlNetInpaintingPipeline.from_pretrained(
    "black-forest-labs/FLUX.1-dev",
    controlnet=controlnet,
    transformer=transformer,
    torch_dtype=torch.bfloat16
).to("cuda")

# 将模型设置为 bfloat16 精度
pipe.transformer.to(torch.bfloat16)
pipe.controlnet.to(torch.bfloat16)

# 定义图片尺寸
size = (768, 768)

# 定义 VLM 生成提示词的函数
def generate_prompt_with_vlm(image_path):
    pixel_values = load_image_vlm(image_path, max_num=12).to(torch.bfloat16).cuda()
    assert pixel_values.numel() > 0, "Pixel values are empty!"
    generation_config = dict(max_new_tokens=1024, do_sample=False, num_beams=1)
    question = '<image>\nPlease read this English meme and describe the image content of the picture without describing the text, I will use your description to assist in recovering the picture without text, the form of the description should be summarized in the form of words that can be understood by the literal graphical model, for example, flux inpainting can be understood by the description, please give me the corresponding description in English prompt. Do not describe any of the text in the diagram.'
    response, history = vlm_model.chat(vlm_tokenizer, pixel_values, question, generation_config, history=None, return_history=True)
    return response

# 遍历输入目录中的所有图片
for filename in os.listdir(mask_dir):
    if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif')):
        # 构建输入图片和掩码图片的路径
        image_path = os.path.join(input_dir, filename)
        mask_path = os.path.join(mask_dir, filename)
        output_path = os.path.join(output_dir, filename)

        # +++ 新增跳过已存在文件的检查 +++
        if os.path.exists(output_path):
            print(f"[INFO] Skip processed file: {filename}")
            continue

        # 加载图片和掩码
        image = load_image(image_path).convert("RGB").resize(size)
        mask = load_image(mask_path).convert("RGB").resize(size)

        # 使用 VLM 生成提示词
        prompt = generate_prompt_with_vlm(image_path)
        print(f"Generated prompt for {filename}: {prompt}")

        # 设置随机种子
        generator = torch.Generator(device="cuda").manual_seed(24)

        # 进行修复
        result = pipe(
            prompt=prompt,
            height=size[1],
            width=size[0],
            control_image=image,  # 输入图片
            control_mask=mask,    # 掩码图片
            num_inference_steps=24,
            generator=generator,
            controlnet_conditioning_scale=0.9,
            guidance_scale=3.5,
            negative_prompt=negative_prompt,
            true_guidance_scale=3.5  
        ).images[0]

        # 保存修复后的图片
        result.save(output_path)
        print(f"[INFO] Successfully inpainted and saved: {output_path}")

print("All images processed and saved successfully.")