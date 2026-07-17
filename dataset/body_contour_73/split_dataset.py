import os
import shutil
import random
import glob
from typing import List, Tuple

def split_dataset(
    images_dir: str,
    labels_dir: str,
    output_dir: str,
    val_size: int = 600,
    seed: int = 42
) -> None:
    """
    随机将图像和对应的npy标注文件划分为训练集和验证集，并分别保存。

    Args:
        images_dir: 原始图像文件夹路径（包含 .jpg, .png 等）
        labels_dir: 原始npy标注文件夹路径（与图像同名，扩展名为 .npy）
        output_dir: 输出根目录，会在其下创建 train/ 和 val/ 文件夹
        val_size: 验证集样本数量（默认600）
        seed: 随机种子，保证可重复性
    """
    # 设置随机种子
    random.seed(seed)

    # 获取所有图像文件（支持常见格式）
    image_extensions = ('*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff')
    image_paths = []
    for ext in image_extensions:
        image_paths.extend(glob.glob(os.path.join(images_dir, ext)))
    
    if not image_paths:
        raise ValueError(f"在 {images_dir} 中未找到任何图像文件！")

    # 提取图像文件名（不含扩展名）
    base_names = []
    for img_path in image_paths:
        basename = os.path.splitext(os.path.basename(img_path))[0]
        base_names.append(basename)

    # 检查每个图像是否有对应的 .npy 文件
    valid_pairs = []
    for name in base_names:
        npy_path = os.path.join(labels_dir, name + '.npy')
        if os.path.exists(npy_path):
            valid_pairs.append((name, npy_path))
        else:
            print(f"警告: 图像 {name} 没有对应的 npy 文件，跳过")

    if not valid_pairs:
        raise RuntimeError("没有找到任何有效的（图像，npy）配对！")

    total = len(valid_pairs)
    if val_size > total:
        raise ValueError(f"验证集大小 {val_size} 大于总样本数 {total}！请减小验证集大小。")

    # 随机打乱配对列表
    random.shuffle(valid_pairs)

    # 分割验证集和训练集
    val_pairs = valid_pairs[:val_size]
    train_pairs = valid_pairs[val_size:]

    # 创建输出目录结构
    train_img_dir = os.path.join(output_dir, 'train', 'images')
    train_label_dir = os.path.join(output_dir, 'train', 'labels')
    val_img_dir = os.path.join(output_dir, 'val', 'images')
    val_label_dir = os.path.join(output_dir, 'val', 'labels')

    for d in [train_img_dir, train_label_dir, val_img_dir, val_label_dir]:
        os.makedirs(d, exist_ok=True)

    # 拷贝训练集文件
    print(f"拷贝训练集 ({len(train_pairs)} 张)...")
    for name, npy_path in train_pairs:
        # 查找原始图像完整路径
        src_img = None
        for ext in image_extensions:
            candidate = os.path.join(images_dir, name + ext[1:])  # 去掉开头的 *
            if os.path.exists(candidate):
                src_img = candidate
                break
        if src_img is None:
            print(f"错误: 找不到图像 {name} 的原始文件，跳过")
            continue
        
        dst_img = os.path.join(train_img_dir, os.path.basename(src_img))
        dst_npy = os.path.join(train_label_dir, os.path.basename(npy_path))
        shutil.copy2(src_img, dst_img)
        shutil.copy2(npy_path, dst_npy)

    # 拷贝验证集文件
    print(f"拷贝验证集 ({len(val_pairs)} 张)...")
    for name, npy_path in val_pairs:
        src_img = None
        for ext in image_extensions:
            candidate = os.path.join(images_dir, name + ext[1:])
            if os.path.exists(candidate):
                src_img = candidate
                break
        if src_img is None:
            print(f"错误: 找不到图像 {name} 的原始文件，跳过")
            continue
        
        dst_img = os.path.join(val_img_dir, os.path.basename(src_img))
        dst_npy = os.path.join(val_label_dir, os.path.basename(npy_path))
        shutil.copy2(src_img, dst_img)
        shutil.copy2(npy_path, dst_npy)

    print("数据集划分完成！")
    print(f"训练集: {len(train_pairs)} 张，保存于 {os.path.join(output_dir, 'train')}")
    print(f"验证集: {len(val_pairs)} 张，保存于 {os.path.join(output_dir, 'val')}")


if __name__ == "__main__":

    # IMAGES_DIR = "/data/xiaoshuai/body_keypoint/train0609/_images/"      # 原始图像文件夹
    # LABELS_DIR = "/data/xiaoshuai/body_keypoint/train0609/_box_correct_annos/"      # 原始 .npy 标注文件夹
    # OUTPUT_DIR = "/data/xiaoshuai/body_keypoint_train/train_0610/"  # 输出根目录

    # split_dataset(IMAGES_DIR, LABELS_DIR, OUTPUT_DIR, val_size=600)
    
    IMAGES_DIR = "/data/xiaoshuai/body_keypoint/train0713/_images/"      # 原始图像文件夹
    LABELS_DIR = "/data/xiaoshuai/body_keypoint/train0713/_box_correct_annos/"      # 原始 .npy 标注文件夹
    OUTPUT_DIR = "/data/xiaoshuai/body_keypoint_train/train_0713/"  # 输出根目录

    split_dataset(IMAGES_DIR, LABELS_DIR, OUTPUT_DIR, val_size=0)