import cv2
import os
import glob
import numpy as np

from tqdm import tqdm

from nets.nn import FaceDetector
from nets.damofd import DAMOFD


def main():
    # ========== 修改开始 ==========
    # 输入输出目录（请根据实际情况修改）
    # input_dir = "/data/xiaoshuai/teeth_restoration/nano-generate/0625/"
    # base_output_dir = "/data/xiaoshuai/teeth_restoration/dataset/0625" 
    
    # input_dir = "/data/xiaoshuai/teeth_restoration/nano-generate/0626/"
    # base_output_dir = "/data/xiaoshuai/teeth_restoration/dataset/0626" 
    
    input_dir = "/data/xiaoshuai/teeth_restoration/dataset/old_collect/"
    base_output_dir = "/data/xiaoshuai/teeth_restoration/dataset/old_collect_face" 
    
    # 创建子目录：原始裁切和缩放结果
    crop_dir = os.path.join(base_output_dir, "crop")
    resize_dir = os.path.join(base_output_dir, "resize_1024")
    os.makedirs(crop_dir, exist_ok=True)
    os.makedirs(resize_dir, exist_ok=True)

    # 加载检测器（与原来相同）
    model_path = "weights/SCRFD_10G.onnx"
    detector_scrfd = FaceDetector(onnx_file=model_path)
    detector_scrfd.prepare(-1)

    model_path = "weights/DamoFD_10g_shape640x640.onnx"
    detector = DAMOFD(model_file=model_path)
    detector.prepare(-1)

    # 获取图像列表
    image_names = sorted(glob.glob(f"{input_dir}/*.png") + glob.glob(f"{input_dir}/*.jpg") +
                         glob.glob(f"{input_dir}/*.jpeg") + glob.glob(f"{input_dir}/*.JPG") + glob.glob(f"{input_dir}/*.webp"))
    print(f"There are {len(image_names)} images.")

    for image_name in tqdm(image_names):
        if 'error' in image_name:
            continue

        # 读取图像
        input_image = cv2.imread(image_name)
        if input_image is None:
            continue
        h, w = input_image.shape[:2]

        # -------- 人脸检测（复用原有策略）--------
        # 根据图像尺寸选择检测方式
        if h == w and h in (512, 1024):
            boxes, _ = detector.detect_small(input_image, input_size=(640, 640))
            if len(boxes) == 0:
                boxes, _ = detector.detect(input_image, input_size=(640, 640))
        else:
            boxes, _ = detector.detect(input_image, input_size=(640, 640))
            if len(boxes) == 0:
                boxes, _ = detector.detect_small(input_image, input_size=(640, 640))

        # 若未检测到，换用 SCRFD
        if len(boxes) == 0:
            if h == w and h in (512, 1024):
                boxes, _ = detector_scrfd.detect(input_image, input_size=(512, 512))
                if len(boxes) == 0:
                    boxes, _ = detector_scrfd.detect(input_image, input_size=(640, 640))
            else:
                boxes, _ = detector_scrfd.detect(input_image, input_size=(640, 640))
                if len(boxes) == 0:
                    boxes, _ = detector_scrfd.detect(input_image, input_size=(512, 512))

        # 仍然没有检测到 → 保存到 error 目录并跳过
        if len(boxes) == 0:
            # cv2.imwrite(os.path.join(error_dir, os.path.basename(image_name)), input_image)
            print(f"No face detected: {image_name}")
            continue

        # -------- 选择最大人脸（按面积）--------
        # boxes: [x1, y1, x2, y2, score]
        best_box = boxes[0]
        max_area = (best_box[2] - best_box[0]) * (best_box[3] - best_box[1])
        for box in boxes[1:]:
            x1, y1, x2, y2, _ = box
            area = (x2 - x1) * (y2 - y1)
            if area > max_area:
                max_area = area
                best_box = box

        x1, y1, x2, y2, _ = best_box
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        # if x1 >= x2 or y1 >= y2:
        #     cv2.imwrite(os.path.join(error_dir, os.path.basename(image_name)), input_image)
        #     print(f"Invalid box: {image_name}")
        #     continue

        # -------- 外扩 1.1 倍并计算正方形边长 --------
        w_face = x2 - x1
        h_face = y2 - y1
        # 外扩后的宽高
        w_new = w_face * 1.1
        h_new = h_face * 1.1
        side = int(round(max(w_new, h_new)))

        # 限制边长不超过图像的最小尺寸（确保无黑边）
        side = min(side, w, h)
        if side <= 0:
            side = 1

        # 以人脸框中心为基准计算正方形左上角
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        x0 = int(round(cx - side / 2.0))
        y0 = int(round(cy - side / 2.0))

        # 平移正方形使其完全位于图像内部（无黑边）
        x0 = max(0, min(x0, w - side))
        y0 = max(0, min(y0, h - side))

        # -------- 裁切正方形（无黑边）--------
        crop_img = input_image[y0:y0 + side, x0:x0 + side]

        # -------- 保存原始裁切（正方形，尺寸 ≤ min(w,h)）--------
        base_name = os.path.splitext(os.path.basename(image_name))[0]
        crop_save_path = os.path.join(crop_dir, base_name + ".png")
        cv2.imwrite(crop_save_path, crop_img)

        # -------- 缩放至 1024x1024 并保存 --------
        resize_img = cv2.resize(crop_img, (1024, 1024), interpolation=cv2.INTER_LINEAR)
        resize_save_path = os.path.join(resize_dir, base_name + ".png")
        cv2.imwrite(resize_save_path, resize_img)

        # 可选：处理成功的信息
        # print(f"Processed: {image_name}")
    # ========== 修改结束 ==========


if __name__ == '__main__':
    main()