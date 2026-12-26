"""
将 YOLO 格式数据集转换为 COCO JSON 格式（用于 torchvision Faster R-CNN 训练）

YOLO 格式: class_id x_center y_center width height  (归一化 0~1)
COCO 格式: bbox = [x_min, y_min, width, height]    (绝对像素)
"""
import os
import json
from pathlib import Path
from PIL import Image
from tqdm import tqdm

# ========== 配置 ==========
DATA_DIR = Path(r"D:\Kilig\PycharmProjects\PythonProject23\data\data")
OUTPUT_DIR = Path(r"D:\Kilig\PycharmProjects\PythonProject23\data\data\coco_annotations")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 类别名称（必须与 dataset.yaml 一致）
CLASSES = [
    "HM", "LQS", "QHS", "MS",
    "A1_SU-35", "A2_C-130", "A3_C-17", "A4_C-5", "A5_F-16",
    "A6_TU-160", "A7_E-3", "A8_B-52", "A9_P-3C", "A10_B-1B",
    "A11_E-8", "A12_TU-22", "A13_F-15", "A14_KC-135", "A15_F-22",
    "A16_FA-18", "A17_TU-95", "A18_KC-10", "A19_SU-34", "A20_SU-24",
    "FSC"
]


def yolo_to_coco(split: str):
    """转换一个划分集 (train/val/test) 为 COCO JSON"""
    img_dir = DATA_DIR / "images" / split
    label_dir = DATA_DIR / "labels" / split

    if not img_dir.is_dir():
        print(f"跳过 {split}: {img_dir} 不存在")
        return

    coco_images = []
    coco_annotations = []
    ann_id = 1

    image_files = sorted([f for f in os.listdir(img_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
    print(f"正在转换 {split}: {len(image_files)} 张图片...")

    for img_id, img_name in enumerate(tqdm(image_files), start=1):
        img_path = img_dir / img_name
        # 读取图片尺寸
        with Image.open(img_path) as img:
            w_img, h_img = img.size

        coco_images.append({
            "id": img_id,
            "file_name": img_name,
            "width": w_img,
            "height": h_img,
        })

        # 对应的 YOLO label 文件
        label_name = os.path.splitext(img_name)[0] + ".txt"
        label_path = label_dir / label_name
        if not label_path.exists():
            continue  # 空图片（无目标）

        with open(label_path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) < 5:
                    continue
                class_id = int(parts[0])
                x_center = float(parts[1]) * w_img
                y_center = float(parts[2]) * h_img
                w_box = float(parts[3]) * w_img
                h_box = float(parts[4]) * h_img

                # COCO bbox: [x_min, y_min, width, height]
                x_min = x_center - w_box / 2
                y_min = y_center - h_box / 2

                # 过滤无效框
                if w_box <= 0 or h_box <= 0:
                    continue

                # COCO category_id 从 1 开始（YOLO 从 0 开始）
                category_id = class_id + 1

                coco_annotations.append({
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": category_id,
                    "bbox": [round(x_min, 2), round(y_min, 2), round(w_box, 2), round(h_box, 2)],
                    "area": round(w_box * h_box, 2),
                    "iscrowd": 0,
                })
                ann_id += 1

    # 构建 COCO JSON
    coco_json = {
        "images": coco_images,
        "annotations": coco_annotations,
        "categories": [
            {"id": i + 1, "name": name, "supercategory": "object"}
            for i, name in enumerate(CLASSES)
        ],
    }

    out_path = OUTPUT_DIR / f"{split}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(coco_json, f, ensure_ascii=False, indent=1)

    print(f"  -> 保存到 {out_path}")
    print(f"     图片数: {len(coco_images)}, 标注数: {len(coco_annotations)}")


if __name__ == "__main__":
    for split in ["train", "val", "test"]:
        yolo_to_coco(split)
    print("\n全部转换完成！")
