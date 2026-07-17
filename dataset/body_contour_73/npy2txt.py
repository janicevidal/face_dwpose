import numpy as np
import os
from glob import glob
from tqdm import tqdm

def convert_npy_to_txt(image_dir, npy_dir, output_txt_path):
    """
    将 npy 格式的标注转换为 txt 文件，每行记录图像名和对应的检测框。
    """
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp']
    image_paths = []
    for ext in image_extensions:
        image_paths.extend(glob(os.path.join(image_dir, ext)))
    
    if not image_paths:
        print(f"警告: 在 {image_dir} 中没有找到任何图像文件")
        return

    with open(output_txt_path, 'w') as f_out:
        for img_path in tqdm(image_paths, desc="处理中"):
            img_name = os.path.basename(img_path)
            npy_name = os.path.splitext(img_name)[0] + '.npy'
            npy_path = os.path.join(npy_dir, npy_name)

            if not os.path.exists(npy_path):
                continue

            try:
                infodict = np.load(npy_path, allow_pickle=True).tolist()
                bboxes = infodict["bbox"]
            except Exception as e:
                print(f"读取 {npy_path} 失败: {e}")
                continue

            # 修正：使用 len() 判断是否为空，避免数组歧义
            if len(bboxes) == 0:
                print(f"{npy_path} 为空")
                continue

            # 如果 bboxes 是 NumPy 数组，转换为列表（确保迭代和取值顺利）
            if hasattr(bboxes, 'tolist'):
                bboxes = bboxes.tolist()

            for bbox in bboxes:
                coords = [str(float(v)) for v in bbox]
                line = f"{img_name} " + " ".join(coords) + "\n"
                f_out.write(line)

    print(f"转换完成！结果已保存至: {output_txt_path}")

if __name__ == "__main__":
    image_dir = "/data/xiaoshuai/body_keypoint_train/train_0610/val/images/" 
    npy_dir = "/data/xiaoshuai/body_keypoint_train/train_0610/val/labels/"
    output_txt_path = "/data/xiaoshuai/body_keypoint_train/train_0610/val/annotations/val_boxes.txt"

    convert_npy_to_txt(image_dir, npy_dir, output_txt_path)