import cv2
import os
import glob
import numpy as np
from tqdm import tqdm
from rtmlib import YOLOX
from body_contour_model import BodyContourModel

def draw_circles(img, center, radius, face_colors, alpha=1.0):
    if alpha == 1.0:
        img = cv2.circle(img, (int(center[0]), int(center[1])), int(radius),
                         face_colors, -1)
    else:
        img = cv2.circle(img.copy(), (int(center[0]), int(center[1])),
                         int(radius), face_colors, -1)
        img = cv2.addWeighted(img, 1 - alpha, img, alpha, 0)
    return img

def check_skeleton_lengths(keypoints, skeleton_links, scores=None, kpt_thr=0.3, zscore_threshold=3.0):
    if keypoints.ndim == 2:
        keypoints = keypoints[np.newaxis, ...]
    N, K, _ = keypoints.shape
    if scores is None:
        scores = np.ones((N, K))
    elif scores.ndim == 1:
        scores = scores[np.newaxis, :]

    lengths = []
    for n in range(N):
        for i, j in skeleton_links:
            if scores[n, i] >= kpt_thr and scores[n, j] >= kpt_thr:
                dist = np.linalg.norm(keypoints[n, i] - keypoints[n, j])
                if dist > 0:
                    lengths.append(dist)
    if len(lengths) < 2:
        return []

    lengths = np.array(lengths)
    mean, std = np.mean(lengths), np.std(lengths)
    lower, upper = mean - zscore_threshold * std, mean + zscore_threshold * std

    abnormal = set()
    for n in range(N):
        for idx, (i, j) in enumerate(skeleton_links):
            if scores[n, i] >= kpt_thr and scores[n, j] >= kpt_thr:
                dist = np.linalg.norm(keypoints[n, i] - keypoints[n, j])
                if dist < lower or dist > upper:
                    abnormal.add(idx)
    return list(abnormal)

def main():    
    # input_dir = "/data/xiaoshuai/body_keypoint_train/train_0610/val/images/"
    # output_dir = "/data/xiaoshuai/body_keypoint_train/results_onnx_star"
    
    input_dir = "/home/zhangxiaoshuai/Data/contour_kpts/"
    output_dir = "/home/zhangxiaoshuai/Data/contour_kpts_results"
    
    show_score = True
    show_idx = True
    
    os.makedirs(output_dir, exist_ok=True)

    device = 'cuda'
    backend = 'onnxruntime'
    human_detector = YOLOX(onnx_model='/data/xiaoshuai/facial_lanmark/face_detect/weights/yolox_l.onnx',
                           backend=backend, device=device)
    
    body_model = BodyContourModel(onnx_model = '/home/zhangxiaoshuai/Project/face_dwpose/mmdeploy_model/mmpose/ort_body/version_1_end2end.onnx',
                                  model_input_size=(192, 192),
                                  mean = (123.675, 116.28, 103.53),
                                  std = (58.395, 57.12, 57.375),
                                  backend=backend,
                                  device=device)
    
    skeleton_links = [
        (0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 8), (8, 9),
        (9, 10), (10, 11), (11, 12), (12, 13), (13, 14), (14, 15), (15, 16), (16, 17),
        (17, 18), (18, 19), (19, 20), (20, 21), (21, 22), (22, 23), (23, 24), (24, 25), 
        (25, 26), (25, 27), (27, 28), (28, 29), (29, 30), (30, 31), (31, 32), (32, 33), (33, 34), (34, 35), (35, 37), (37, 36), (37, 38), (38, 39),
        (39, 40), (40, 41), (41, 42), (42, 43), (43, 44), (44, 45), (45, 46), (46, 47), (47, 48), (48, 49), (49, 50), (50, 51), (51, 52), (52, 53), 
        (53, 54), (54, 55), (55, 56), (56, 57), (57, 58), (58, 59), (59, 60), (60, 61), (61, 62), 
        (63, 67), (67, 65), (64, 67), (67, 66), (66, 68), (68, 72), (72, 70), (69, 72), (72, 71)]

    image_names = sorted(glob.glob(f"{input_dir}/*.png") + glob.glob(f"{input_dir}/*.jpg") +
                         glob.glob(f"{input_dir}/*.jpeg") + glob.glob(f"{input_dir}/*.JPG"))

    print(f"There are {len(image_names)} images.")

    # 打开txt文件，每个图像的记录以图像名开头，后面列出该图像的所有关键点
    txt_path = os.path.join(output_dir, 'contour_results.txt')
    with open(txt_path, 'w') as f:
        for image_name in tqdm(image_names):
            input_image = cv2.imread(image_name)
            if input_image is None:
                print(f"Failed to read image: {image_name}")
                continue
            
            bboxes = human_detector(input_image)
            
            image = cv2.cvtColor(input_image, cv2.COLOR_BGR2RGB)
            img_w, img_h = image.shape[1], image.shape[0]
        
            keypoints, scores = body_model(image, bboxes=bboxes)
            
            # ---------- 写入当前图像的点位信息 ----------
            f.write(f"{os.path.basename(image_name)}\n")
            for person_idx, (person_kpts, person_scores) in enumerate(zip(keypoints, scores)):
                for kpt_idx, (x, y) in enumerate(person_kpts):
                    f.write(f"{person_idx} {kpt_idx} {x:.2f} {y:.2f} {person_scores[kpt_idx]:.3f}\n")
            f.write("\n")   # 空行分隔不同图像
            # -----------------------------------------
            
            img_show = input_image.copy()
            
            kpt_thr = 0.3
            
            for person_kpts, person_scores in zip(keypoints, scores):
                kpts = np.array(person_kpts)      # (K, 2)
                score = np.array(person_scores)   # (K,)
                
                # 有效关键点掩码：分数达标 且 坐标在图像内 
                valid_mask = (score >= kpt_thr) & \
                             (kpts[:, 0] >= 0) & (kpts[:, 0] < img_w) & \
                             (kpts[:, 1] >= 0) & (kpts[:, 1] < img_h)
                
                # 修正分数：将越界点分数置零
                score_for_check = score.copy()
                score_for_check[~valid_mask] = 0.0
                
                # 计算异常连接
                abnormal_links = check_skeleton_lengths(
                    kpts[np.newaxis, ...],
                    skeleton_links,
                    scores=score_for_check[np.newaxis, ...],  # (1, K)
                    kpt_thr=kpt_thr,
                    zscore_threshold=3.0
                )
                
                # 计算每个关键点是否有正常连接（两端有效且非异常)
                has_valid_link = np.zeros(len(kpts), dtype=bool)
                for sk_id, (i, j) in enumerate(skeleton_links):
                    if sk_id in abnormal_links:
                        continue
                    if valid_mask[i] and valid_mask[j]:
                        has_valid_link[i] = True
                        has_valid_link[j] = True
                
                # 绘制关键点（只绘制有效点，且除索引31外必须有有效连接)
                radius = 2
                for kid in range(len(kpts)):
                    if not valid_mask[kid]:
                        continue
                    if kid != 31 and not has_valid_link[kid]:
                        continue

                    x, y = int(kpts[kid, 0]), int(kpts[kid, 1])
                    draw_circles(img_show, (x, y), radius=2, face_colors=(0, 0, 255))

                    if show_score:
                        text = f"{score[kid]:.2f}"
                        cv2.putText(img_show, text, (x + radius, y - radius),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                    if show_idx:
                        idx_text = str(kid)
                        cv2.putText(img_show, idx_text, (x - radius, y - radius - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
                
                # 绘制连接（两端有效且非异常)
                for sk_id, (i, j) in enumerate(skeleton_links):
                    if sk_id in abnormal_links:
                        continue
                    if not (valid_mask[i] and valid_mask[j]):
                        continue
                    p1 = (int(kpts[i, 0]), int(kpts[i, 1]))
                    p2 = (int(kpts[j, 0]), int(kpts[j, 1]))
                    cv2.line(img_show, p1, p2, (0, 255, 0), thickness=1)
            
            cv2.imwrite(os.path.join(output_dir, image_name.split('/')[-1]), img_show)

if __name__ == '__main__':
    main()