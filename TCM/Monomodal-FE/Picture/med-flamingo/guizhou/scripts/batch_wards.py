from huggingface_hub import hf_hub_download
import torch
import os
import sys  # 先导入 sys
from pathlib import Path

# ========== 第一步：GPU 显存优化（程序启动时立即生效） ==========
# 清理 GPU 冗余缓存，释放可用显存
torch.cuda.empty_cache()
# 限制当前进程占用 95% 的 GPU 显存，避免独占导致的溢出
torch.cuda.set_per_process_memory_fraction(0.95)

# ========== 配置正确的项目根目录 ==========
# 脚本实际路径：/home/zhangxiaohan/Bone/StageOne/Picture/big/med-flamingo-master/scripts
project_root = '/home/zhangxiaohan/Bone/StageOne/Picture/big/med-flamingo-master'
# 将项目根目录插入 sys.path 首位，确保模块优先导入
if project_root not in sys.path:
    sys.path.insert(0, project_root)
print(f"项目根目录已添加到 sys.path: {project_root}")
print(f"当前 sys.path 首位: {sys.path[0]}")

# ========== 导入依赖和 src 模块 ==========
from open_flamingo import create_model_and_transforms
from accelerate import Accelerator
from einops import repeat
from PIL import Image
import re

from src.utils import FlamingoProcessor
# 优先导入 demo_utils（保证 image_paths 和 clean_generation 与正常运行时一致）
try:
    from demo_utils import image_paths, clean_generation
except Exception as e:
    print(f"导入 demo_utils 失败: {e}，将手动配置图片路径（与正常路径一致）")
    # 定义 clean_generation 兜底函数（与正常运行时逻辑一致）
    def clean_generation(text):
        return text.strip()
    # 手动配置与正常运行时完全一致的图片目录
    IMAGE_DIR = "/home/sharing/disk3/zhangxiaohan/Bone/StageOne/Picture/predict_image/bone_diff/double_front"
    image_paths = []
    if os.path.exists(IMAGE_DIR):
        # 遍历目录下所有图片文件（按正常逻辑筛选格式）
        for file in os.listdir(IMAGE_DIR):
            if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                image_paths.append(os.path.join(IMAGE_DIR, file))
    print(f"获取到 {len(image_paths)} 张图片待处理")

def extract_number_from_filename(filename):
    """从文件名中提取数字编号（与正常运行时逻辑一致）"""
    match = re.search(r"(\d+)", Path(filename).stem)
    return int(match.group(1)) if match else -1

def process_single_image(model, processor, device, model_dtype, image_path, prompt_template):
    """
    处理单张图片（使用 float16 精度，规避 bfloat16 的三角矩阵操作兼容性问题）
    """
    try:
        demo_image = Image.open(image_path)
        # 确保图片为 RGB 格式（与正常运行时一致）
        if demo_image.mode != 'RGB':
            demo_image = demo_image.convert('RGB')
    except Exception as e:
        print(f"打开图片 {image_path} 失败: {e}")
        return None, f"打开图片失败: {e}"

    # 核心：禁用梯度计算（与正常运行时一致）
    with torch.no_grad():
        try:
            # 图像预处理
            pixels = processor.preprocess_images([demo_image])
            pixels = repeat(pixels, 'N c h w -> b N T c h w', b=1, T=1)
            # 仅图片张量转为 float16 精度 + 迁移到设备
            pixels = pixels.to(dtype=model_dtype).to(device)

            # 提示生成与编码（与正常运行时一致）
            prompt = prompt_template
            tokenized_data = processor.encode_text(prompt)
            # input_ids 仅迁移到设备，保持 Long 类型（不转浮点精度）
            input_ids = tokenized_data["input_ids"].to(device)
            # attention_mask 仅迁移到设备，保持原有类型
            attention_mask = tokenized_data["attention_mask"].to(device)

            # 文本生成（参数与正常运行时完全一致）
            generated_text = model.generate(
                vision_x=pixels,
                lang_x=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=8,
                pad_token_id=tokenizer.eos_token_id if hasattr(tokenizer, 'eos_token_id') else 0, # 解决 pad_token_id 警告
            )

            # 解码并清理生成结果（与正常运行时一致）
            response = processor.tokenizer.decode(generated_text[0])
            response = clean_generation(response)
        except Exception as e:
            print(f"处理图片 {image_path} 失败: {e}")
            if 'demo_image' in locals():
                del demo_image
            torch.cuda.empty_cache()
            return None, f"处理图片失败: {e}"

    # 释放中间变量显存（与正常运行时一致）
    del pixels, input_ids, attention_mask, generated_text, demo_image
    torch.cuda.empty_cache()

    number = extract_number_from_filename(image_path)
    return number, response

def main():
    # 初始化加速器（与正常运行时一致）
    accelerator = Accelerator()
    device = accelerator.device
    print(f"当前使用计算设备: {device}")
    print('Loading model..')

    # ========== 模型路径配置（与正常运行时完全一致，无拼写错误） ==========
    llama_path = '/home/sharing/disk1/CM/llama-7b'
    clip_pretrained_path = "/home/zhangxiaohan/Bone/openai/open_clip_model.safetensors"
    checkpoint_path = "/home/sharing/disk1/CM/med-flamingo/model.pt"
    output_dir = "/home/zhangxiaohan/Bone/StageOne/Picture/big/med-flamingo-master/output"

    # 路径存在性验证（与正常运行时一致）
    if not os.path.exists(llama_path):
        raise ValueError('Llama model not yet set up, please check path!')
    if not os.path.exists(clip_pretrained_path):
        raise FileNotFoundError(f"CLIP 权重文件不存在：{clip_pretrained_path}")
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Med-Flamingo 权重文件不存在：{checkpoint_path}")
    os.makedirs(output_dir, exist_ok=True)

    # ========== 核心修正：强制使用 float16 精度（规避 bfloat16 兼容性问题） ==========
    model_dtype = torch.float16  # 不再使用 bfloat16，直接切换为 float16
    print("强制使用 float16 精度，规避 bfloat16 的 triu_tril_cuda_template 兼容性错误")

    # ========== 创建模型和转换器（与正常运行时一致，移除无效参数） ==========
    global tokenizer # 全局声明 tokenizer，解决 generate 中的 pad_token_id 问题
    model, image_processor, tokenizer = create_model_and_transforms(
        clip_vision_encoder_path="ViT-L-14",
        clip_vision_encoder_pretrained=clip_pretrained_path,
        lang_encoder_path=llama_path,
        tokenizer_path=llama_path,
        cross_attn_every_n_layers=4
    )

    # 手动将模型转为 float16 精度（与正常运行时一致）
    model.vision_encoder = model.vision_encoder.to(dtype=model_dtype).to(device)
    model.lang_encoder = model.lang_encoder.to(dtype=model_dtype).to(device)
    model = model.to(dtype=model_dtype).to(device)

    # ========== 加载预训练权重（与正常运行时一致） ==========
    print(f'Downloaded Med-Flamingo checkpoint to {checkpoint_path}')
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint, strict=False)
    model = model.to(dtype=model_dtype)

    # ========== 启用梯度检查点（与正常运行时一致） ==========
    if hasattr(model, 'gradient_checkpointing_enable'):
        model.gradient_checkpointing_enable()
        print("已启用梯度检查点，进一步降低显存占用")
    if hasattr(model.lang_encoder, 'gradient_checkpointing_enable'):
        model.lang_encoder.gradient_checkpointing_enable()

    # ========== 模型准备（与正常运行时一致） ==========
    processor = FlamingoProcessor(tokenizer, image_processor)
    model = accelerator.prepare(model)
    model.eval()  # 推理模式

    # ========== 提示词模板（与正常运行时完全一致，一字不差！） ==========
    prompt_template = "You are a helpful medical assistant. Analyze the image and provide the single most likely answer. <image>Question:Is the knee joint of this patient varus or valgus? Answer: "

    # ========== 批量处理图片（与正常运行时一致的逻辑） ==========
    results = []
    if len(image_paths) == 0:
        print("警告：未获取到任何图片路径，将生成默认内容")
        results.append((0, "未检测到待处理图片，请检查图片路径配置"))
    else:
        for image_path in image_paths:
            number, response = process_single_image(
                model=model,
                processor=processor,
                device=device,
                model_dtype=model_dtype,
                image_path=image_path,
                prompt_template=prompt_template
            )
            # 仅过滤 None 编号且无有效响应的情况（与正常运行时一致）
            if number is not None:
                print(f"Image: {image_path} (#{number}) - Answer: {response}")
                results.append((number, response))
            else:
                # 保留错误信息但不加入有效结果（与正常运行时一致）
                print(f"Image: {image_path} - 无效结果，跳过保存")

    # ========== 排序并保存结果（与正常运行时完全一致的格式） ==========
    # 按图片编号升序排序
    results.sort(key=lambda x: x[0])
    output_file = os.path.join(output_dir, 'closeup_ward.txt')

    # 按正常格式写入（UTF-8 编码，与正常结果格式一致）
    with open(output_file, 'w', encoding='utf-8') as f:
        if len(results) == 0:
            f.write('{"提示": "未处理到有效图片，请检查图片路径或模型配置"}\n')
        else:
            for number, response in results:
                # 与正常结果格式完全一致：编号为数字，值为完整响应
                f.write(f'{{"{number}": "{response}"}}\n')

    print(f"\n✅ 所有回答已按图片编号排序并保存至: {output_file}")
    print(f"共保存 {len(results)} 条结果")
    torch.cuda.empty_cache()

if __name__ == "__main__":
    main()