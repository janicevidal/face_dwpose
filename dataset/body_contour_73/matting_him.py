import os
import glob
import cv2
import numpy as np
from tqdm import tqdm

def merge_masks_for_image(image_path, mask_dir, output_dir, ext='.png'):
    """
    将某个图像对应的文件夹内所有 matting alpha mask 叠加为一张 mask（取最大值），并保存。

    Args:
        image_path (str): 原始图像文件路径（仅用于获取文件名）。
        mask_dir (str): 存放多个实例 mask 的文件夹路径。
        output_dir (str): 输出合并 mask 的目录。
        ext (str): 输出 mask 的文件扩展名（建议 .png）。
    """
    # 获取所有 mask 文件
    mask_files = glob.glob(os.path.join(mask_dir, '*.*'))
    if not mask_files:
        print(f"警告: {mask_dir} 中没有找到 mask 文件，跳过。")
        return

    # 读取第一张 mask 获得尺寸，并初始化叠加结果（全零）
    first_mask = cv2.imread(mask_files[0], cv2.IMREAD_GRAYSCALE)
    if first_mask is None:
        print(f"错误: 无法读取 {mask_files[0]}，跳过。")
        return
    h, w = first_mask.shape
    merged = np.zeros((h, w), dtype=np.uint8)

    # 遍历所有 mask，逐像素取最大值（保留 alpha 连续值）
    for mask_file in mask_files:
        mask = cv2.imread(mask_file, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            continue
        
        # 累积取最大值（合并多个实例的 alpha）
        # merged = np.maximum(merged, mask)
        merged = np.clip(merged.astype(np.int16) + mask.astype(np.int16), 0, 255).astype(np.uint8)

    # 如果输出目录不存在则创建
    os.makedirs(output_dir, exist_ok=True)

    # 生成输出文件名：原图名
    base_name = os.path.splitext(os.path.basename(image_path))[0]
    out_path = os.path.join(output_dir, f"{base_name}{ext}")
    cv2.imwrite(out_path, merged)
    print(f"已保存合并 mask: {out_path}")

def main():
    root_dir = "/data/xiaoshuai/human_matting/dataset/HIM2K/HIM2K/images/natural/"
    mask_root_dir = "/data/xiaoshuai/human_matting/dataset/HIM2K/HIM2K/alphas/natural/"
    
    output_dir = "/data/xiaoshuai/human_matting/dataset/HIM2K/HIM2K/natural_combined_alphas" # 合并后 mask 的输出目录
    image_ext = ".jpg"              # 图片扩展名

    # 查找所有图片文件
    image_files = glob.glob(os.path.join(root_dir, f"*{image_ext}"))
    if not image_files:
        print(f"在 {root_dir} 中没有找到 {image_ext} 文件。")
        return

    for img_path in tqdm(image_files, desc="处理图片"):
        base_name = os.path.splitext(os.path.basename(img_path))[0]
        mask_dir = os.path.join(mask_root_dir, base_name)
        if not os.path.isdir(mask_dir):
            print(f"警告: 没有找到对应的 mask 文件夹 {mask_dir}，跳过。")
            continue
        merge_masks_for_image(img_path, mask_dir, output_dir)

if __name__ == "__main__":
    main()