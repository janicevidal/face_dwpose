import os
import cv2
import numpy as np
from tqdm import tqdm

def parse_wflw_line(line):
    """解析 WFLW 标注行，返回 (img_path, bbox, attrs)"""
    parts = line.strip().split()
    if len(parts) < 207:
        return None, None, None
    img_path = parts[206]
    bbox = list(map(int, parts[196:200]))
    attrs = {
        'pose': int(parts[200]),
        'expression': int(parts[201]),
        'illumination': int(parts[202]),
        'make-up': int(parts[203]),
        'occlusion': int(parts[204]),
        'blur': int(parts[205])
    }
    return img_path, bbox, attrs

def expand_to_square(bbox, img_shape, scale=1.2, fill_value=0):
    """
    根据标注框外扩 scale 倍，然后扩展为正方形（以中心为基准）。
    如果正方形超出图像边界，则返回一个裁剪区域和偏移量，用于后续填充。

    返回:
        crop_x1, crop_y1, crop_x2, crop_y2 : 原图上的裁切区域（可能部分超出）
        offset_left, offset_top : 裁切区域在原图中缺失的像素数（用于填充）
        square_size : 正方形边长
    """
    x1, y1, x2, y2 = bbox
    h, w = img_shape[:2]

    # 1. 外扩
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    bw, bh = x2 - x1, y2 - y1
    new_bw = int(bw * scale)
    new_bh = int(bh * scale)

    # 2. 扩展为正方形
    square_size = max(new_bw, new_bh)
    half = square_size // 2

    # 正方形左上角在原图中的坐标（可能为负）
    sq_x1 = cx - half
    sq_y1 = cy - half
    sq_x2 = cx + half
    sq_y2 = cy + half

    # 3. 计算与图像边界的交集（有效裁切区域）
    crop_x1 = max(0, sq_x1)
    crop_y1 = max(0, sq_y1)
    crop_x2 = min(w, sq_x2)
    crop_y2 = min(h, sq_y2)

    # 4. 计算需要填充的偏移量（如果正方形超出边界）
    offset_left = max(0, -sq_x1)        # 左侧缺失
    offset_top = max(0, -sq_y1)         # 顶部缺失

    return (crop_x1, crop_y1, crop_x2, crop_y2), (offset_left, offset_top), square_size

def extract_multi_conditions_square(
    data_root,
    annotation_file,
    output_dir,
    condition_list,
    scale=1.2,
    min_width=128,
    min_height=96,
    start_index=0,
    save_labels=True,
    fill_value=0          # 填充颜色（0=黑色）
):
    """
    提取满足多个条件的人脸，裁切为正方形并保存。

    参数:
        data_root, annotation_file, output_dir, condition_list: 同前
        scale: 外扩比例
        min_width, min_height: 原始标注框的最小尺寸过滤
        start_index: 起始编号
        save_labels: 是否生成 labels.txt
        fill_value: 填充值，默认为 0（黑色），可设为 255（白色）或边缘像素复制（需复杂处理）
    """
    os.makedirs(output_dir, exist_ok=True)

    with open(annotation_file, 'r') as f:
        lines = f.readlines()

    index = start_index
    label_records = []

    for line in tqdm(lines, desc="Processing"):
        img_path, bbox, attrs = parse_wflw_line(line)
        if img_path is None:
            continue

        # 尺寸过滤（原始标注框）
        x1, y1, x2, y2 = bbox
        w, h = x2 - x1, y2 - y1
        if w < min_width or h < min_height:
            continue

        # 属性匹配
        matched_label = None
        for cond_dict, label_str in condition_list:
            match = True
            for attr, val in cond_dict.items():
                if attrs.get(attr) != val:
                    match = False
                    break
            if match:
                matched_label = label_str
                break
        if matched_label is None:
            continue

        # 读取图像
        full_img_path = os.path.join(data_root, img_path)
        img = cv2.imread(full_img_path)
        if img is None:
            print(f"警告: 无法读取 {full_img_path}，跳过")
            continue

        # 计算正方形裁切参数
        (crop_x1, crop_y1, crop_x2, crop_y2), (offset_left, offset_top), square_size = expand_to_square(
            bbox, img.shape, scale
        )

        # 从原图中裁取有效部分
        cropped_valid = img[crop_y1:crop_y2, crop_x1:crop_x2]

        # 创建正方形画布，用填充色填充
        if len(img.shape) == 3:
            canvas = np.full((square_size, square_size, 3), fill_value, dtype=np.uint8)
        else:
            canvas = np.full((square_size, square_size), fill_value, dtype=np.uint8)

        # 将有效部分放入画布相应位置
        canvas[offset_top:offset_top + (crop_y2 - crop_y1),
               offset_left:offset_left + (crop_x2 - crop_x1)] = cropped_valid

        # 保存为 PNG
        filename = f"{index:04d}.png"
        save_path = os.path.join(output_dir, filename)
        cv2.imwrite(save_path, canvas)

        label_records.append((filename, matched_label))
        index += 1

    if save_labels and label_records:
        label_path = os.path.join(output_dir, "labels.txt")
        with open(label_path, 'w') as f:
            for fname, lbl in label_records:
                f.write(f"{fname} {lbl}\n")
        print(f"标签文件已保存至 {label_path}")

    print(f"共保存 {len(label_records)} 张正方形人脸，编号从 {start_index:04d} 到 {index-1:04d}")


if __name__ == "__main__":
    DATA_ROOT = "/data/xiaoshuai/person/wflw/WFLW_images/"
    ANNO_FILE = os.path.join(DATA_ROOT, "../WFLW_annotations/list_98pt_rect_attr_train_test/list_98pt_rect_attr_train.txt")
    OUTPUT_DIR = "/data/xiaoshuai/person/wflw/combined_cropped"

    # 定义要提取的条件组合：每个元组为 (条件字典, 标签名称)
    conditions = [
        ({'occlusion': 1}, "occlusion"),
        ({'pose': 1}, "pose"),
        ({'expression': 1}, "expression"),
        ({'illumination': 1}, "illumination"),
        ({'make-up': 1}, "make-up"),
        ({'blur': 1}, "blur"),
    ]

    extract_multi_conditions_square(
        data_root=DATA_ROOT,
        annotation_file=ANNO_FILE,
        output_dir=OUTPUT_DIR,
        condition_list=conditions,
        scale=1.5,
        min_width=96,
        min_height=96
    )