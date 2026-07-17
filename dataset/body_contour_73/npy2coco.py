import numpy as np
import json
import cv2
import os
from glob import glob
from tqdm import tqdm

def convert_to_coco_format(image_dir, npy_dir, output_json_path):
    """
    将npy格式的点位标定数据转换为COCO格式，每个图像只处理一个边界框
    
    Args:
        image_dir: 图像文件夹路径
        npy_dir: npy文件文件夹路径
        output_json_path: 输出的JSON文件路径
    """
    
    # 初始化COCO数据结构
    coco_format = {
        "info": {
            "description": "Keypoint Dataset from NPY annotations",
            "version": "1.0",
            "year": 2026,
            "contributor": "",
            "date_created": "2026/01/01"
        },
        "licenses": [{
            "id": 1,
            "name": "Unknown",
            "url": ""
        }],
        "images": [],
        "annotations": [],
        "categories": [{
            "id": 1,
            "name": "person",
            "supercategory": "person",
            "keypoints": [str(i) for i in range(73)],  # 73个关键点
            "skeleton": [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 8), (8, 9), (9, 10), 
                         (10, 11), (11, 12), (12, 13), (13, 14), (14, 15), (15, 16), (16, 17), (17, 18), (18, 19), (19, 20), 
                         (20, 21), (21, 22), (22, 23), (23, 24), (24, 25), (25, 26), (25, 27), (27, 28), (28, 29), (29, 30), 
                         (30, 31), (31, 32), (32, 33), (33, 34), (34, 35), (35, 37), (37, 36), (37, 38), (38, 39), (39, 40), 
                         (40, 41), (41, 42), (42, 43), (43, 44), (44, 45), (45, 46), (46, 47), (47, 48), (48, 49), (49, 50), 
                         (50, 51), (51, 52), (52, 53), (53, 54), (54, 55), (55, 56), (56, 57), (57, 58), (58, 59), (59, 60), 
                         (60, 61), (61, 62), (63, 67), (67, 65), (64, 67), (67, 66), (66, 68), (68, 72), (72, 70), (69, 72), (72, 71)] # 骨架连接（可选）
        }]
    }
    
    # 获取所有图像文件
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp']
    image_paths = []
    for ext in image_extensions:
        image_paths.extend(glob(os.path.join(image_dir, ext)))
    
    # 计数器
    image_id = 0
    annotation_id = 0
    
    # 处理每张图像
    for img_path in tqdm(image_paths, desc="Converting annotations"):
        # 获取对应的npy文件路径
        img_name = os.path.basename(img_path)
        npy_name = os.path.splitext(img_name)[0] + '.npy'
        npy_path = os.path.join(npy_dir, npy_name)
        
        if not os.path.exists(npy_path):
            print(f"Warning: No npy file found for {img_name}")
            continue
        
        # 读取图像获取尺寸
        image = cv2.imread(img_path)
        if image is None:
            print(f"Warning: Cannot read image {img_path}")
            continue
            
        height, width = image.shape[:2]
        
        # 添加图像信息到COCO格式
        coco_format["images"].append({
            "id": image_id,
            "file_name": img_name,
            "width": width,
            "height": height,
            "date_captured": "2026/01/01",
            "license": 1,
            "coco_url": "",
            "flickr_url": ""
        })
        
        # 读取npy文件
        try:
            infodict = np.load(npy_path, allow_pickle=True).tolist()
            kpts = infodict["keypoints"]
            kpts_vis = infodict["visibility"]
            bboxes = infodict["bbox"]
        except Exception as e:
            print(f"Error reading npy file {npy_path}: {e}")
            continue
        
        # 只处理第一个边界框
        if len(bboxes) > 0:
            bbox = bboxes[0]  # 只取第一个边界框
            x1, y1, w, h = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
            # print(f"Processing {img_name}: bbox={bbox}, keypoints={kpts[0]}, visibility={kpts_vis[0]}")  # 调试输出
            
            # 计算面积
            area = float(w * h)
            
            num_valid = 0
            
            # 准备关键点数据 (COCO格式: [x1,y1,v1, x2,y2,v2, ...])
            keypoints = []
            for j in range(73):
                if j < len(kpts):
                    x, y = kpts[j]
                    v = int(kpts_vis[j]) 
                    if v == 0:
                        x, y = 0.0, 0.0  # 不可见点坐标设为0
                    else:
                        num_valid += 1
                    keypoints.extend([float(x), float(y), v])
                else:
                    keypoints.extend([0, 0, 0])
            
            # 添加标注信息到COCO格式
            coco_format["annotations"].append({
                "id": annotation_id,
                "image_id": image_id,
                "category_id": 1,
                "bbox": [float(x1), float(y1), float(w), float(h)],
                "area": float(area),
                "iscrowd": 0,
                "keypoints": keypoints,
                "num_keypoints": num_valid
            })
            
            annotation_id += 1
        
        image_id += 1
    
    # 保存为JSON文件
    with open(output_json_path, 'w') as f:
        json.dump(coco_format, f, indent=4)
    
    print(f"Conversion completed. Saved to {output_json_path}")
    print(f"Total images: {len(coco_format['images'])}")
    print(f"Total annotations: {len(coco_format['annotations'])}")

if __name__ == "__main__":
    
    # image_dir = "/data/xiaoshuai/body_keypoint_train/train_0610/val/images/" 
    # npy_dir = "/data/xiaoshuai/body_keypoint_train/train_0610/val/labels/"
    # output_json_path = "/data/xiaoshuai/body_keypoint_train/train_0610/val/annotations/val_annotations.json"
    
    # image_dir = "/data/xiaoshuai/body_keypoint_train/train_0610/train/images/" 
    # npy_dir = "/data/xiaoshuai/body_keypoint_train/train_0610/train/labels/"
    # output_json_path = "/data/xiaoshuai/body_keypoint_train/train_0610/train/annotations/train_annotations.json"
    
    image_dir = "/data/xiaoshuai/body_keypoint_train/train_0713/train/images/" 
    npy_dir = "/data/xiaoshuai/body_keypoint_train/train_0713/train/labels/"
    output_json_path = "/data/xiaoshuai/body_keypoint_train/train_0713/train/annotations/train_annotations.json"
    
    convert_to_coco_format(image_dir, npy_dir, output_json_path)