"""
模型推理脚本 — 对新数据集进行检测

用法:
  python model/predict.py

输入:  D:\BaiduNetdiskDownload\labelimg_all_modified\images\  (2968 张 .bmp)
模型:  model/model/weights110/weights/best.pt  (YOLO11m 全量增强, mAP50=0.9495)
输出:  model/predict_results/  (标注图 + 统计)
"""

import os
import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO
import argparse

# ========== 路径 ==========
MODEL_PATH = r"D:\Kilig\PycharmProjects\PythonProject23\model\model\weights110\weights\best.pt"
INPUT_DIR = r"D:\BaiduNetdiskDownload\labelimg_all_modified\images"
OUTPUT_DIR = r"D:\Kilig\PycharmProjects\PythonProject23\model\predict_results"

# 25 类名称
CLASS_NAMES = [
    "HM", "LQS", "QHS", "MS",
    "A1_SU-35", "A2_C-130", "A3_C-17", "A4_C-5", "A5_F-16",
    "A6_TU-160", "A7_E-3", "A8_B-52", "A9_P-3C", "A10_B-1B",
    "A11_E-8", "A12_TU-22", "A13_F-15", "A14_KC-135", "A15_F-22",
    "A16_FA-18", "A17_TU-95", "A18_KC-10", "A19_SU-34", "A20_SU-24",
    "FSC"
]

# 置信度阈值
CONF_THRESH = 0.25


def draw_detections(img, detections):
    """在图像上绘制检测框"""
    colors = [
        (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0),
        (255, 0, 255), (0, 255, 255), (128, 0, 0), (0, 128, 0),
        (0, 0, 128), (128, 128, 0), (128, 0, 128), (0, 128, 128),
        (64, 0, 0), (0, 64, 0), (0, 0, 64), (64, 64, 0),
        (192, 0, 0), (0, 192, 0), (0, 0, 192), (192, 192, 0),
        (192, 0, 192), (0, 192, 192), (64, 0, 192), (192, 64, 0),
        (0, 64, 192),
    ]

    for det in detections:
        x1, y1, x2, y2 = map(int, det[:4])
        conf = det[4]
        cls_id = int(det[5])
        label = f"{CLASS_NAMES[cls_id]} {conf:.2f}"
        color = colors[cls_id % len(colors)]

        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

        # 标签背景
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
        cv2.rectangle(img, (x1, y1 - th - 4), (x1 + tw + 4, y1), color, -1)
        cv2.putText(img, label, (x1 + 2, y1 - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

    return img


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=MODEL_PATH, help="模型权重路径")
    parser.add_argument("--input", default=INPUT_DIR, help="输入图片目录")
    parser.add_argument("--output", default=OUTPUT_DIR, help="输出目录")
    parser.add_argument("--conf", type=float, default=CONF_THRESH, help="置信度阈值")
    parser.add_argument("--nosave", action="store_true", help="不保存标注图（仅统计）")
    args = parser.parse_args()

    OUT_DIR = Path(args.output)
    IMG_DIR = OUT_DIR / "images"       # 标注图
    CROP_DIR = OUT_DIR / "crops"       # 裁剪目标
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    IMG_DIR.mkdir(exist_ok=True)
    CROP_DIR.mkdir(exist_ok=True)

    # ========== 加载模型 ==========
    print(f"加载模型: {args.model}")
    model = YOLO(args.model)
    print(f"模型类型: {model.model.__class__.__name__}")
    print(f"类别数: {len(CLASS_NAMES)}")

    # ========== 读取所有图片 ==========
    img_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
    img_files = sorted([
        f for f in os.listdir(args.input)
        if os.path.splitext(f)[1].lower() in img_exts
    ])
    print(f"输入图片数: {len(img_files)}")
    print(f"输出目录:   {OUT_DIR}")

    # ========== 推理 ==========
    total_detections = 0
    class_stats = {i: 0 for i in range(len(CLASS_NAMES))}

    for idx, fname in enumerate(img_files):
        img_path = os.path.join(args.input, fname)

        # 推理
        results = model(img_path, conf=args.conf, verbose=False)
        result = results[0]

        # 提取检测结果
        detections = []
        if result.boxes is not None and len(result.boxes) > 0:
            boxes = result.boxes.xyxy.cpu().numpy()
            confs = result.boxes.conf.cpu().numpy()
            cls_ids = result.boxes.cls.cpu().numpy().astype(int)

            for i in range(len(boxes)):
                detections.append([*boxes[i], confs[i], cls_ids[i]])

        total_detections += len(detections)
        for det in detections:
            cls_id = int(det[5])
            class_stats[cls_id] = class_stats.get(cls_id, 0) + 1

        # 保存标注图
        if not args.nosave:
            img = result.plot()  # Ultralytics 自带绘图
            save_path = IMG_DIR / fname
            # 转为 .jpg 输出
            save_path = save_path.with_suffix('.jpg')
            cv2.imwrite(str(save_path), img)

        # 保存裁剪目标
        if not args.nosave and len(detections) > 0:
            img_bgr = cv2.imread(img_path)
            for i, det in enumerate(detections):
                x1, y1, x2, y2 = map(int, det[:4])
                cls_id = int(det[5])
                conf = det[4]
                crop = img_bgr[y1:y2, x1:x2]
                if crop.size > 0:
                    crop_name = f"{os.path.splitext(fname)[0]}_{cls_id}_{i}_{conf:.2f}.jpg"
                    cv2.imwrite(str(CROP_DIR / crop_name), crop)

        # 进度
        if (idx + 1) % 200 == 0 or idx == len(img_files) - 1:
            print(f"  进度: {idx+1}/{len(img_files)}, 已检测 {total_detections} 个目标")

    # ========== 统计 ==========
    print("\n" + "=" * 60)
    print(f"检测完成!")
    print(f"  图片总数:     {len(img_files)}")
    print(f"  检测目标数:   {total_detections}")
    print(f"  平均每图:     {total_detections / max(len(img_files), 1):.2f} 个")
    print(f"  有目标图片:   {sum(1 for f in img_files if ...)} — 略")

    print(f"\n  各类检测数:")
    for cid in sorted(class_stats.keys()):
        count = class_stats[cid]
        if count > 0:
            print(f"    {cid:2d} ({CLASS_NAMES[cid]:<12s}): {count:4d}")

    if not args.nosave:
        print(f"\n  标注图保存:   {IMG_DIR}")
        print(f"  裁剪目标保存: {CROP_DIR}")
    print("=" * 60)
