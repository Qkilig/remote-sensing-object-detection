"""
YOLO11m 预训练脚本 — 在新舰船数据集上训练，生成遥感预训练权重

流程:
  1. 从 D:\BaiduNetdiskDownload\labelimg_all_modified 拆分 train/val/test
  2. 复制到 model/ship_pretrain_data/ 下（不修改原数据）
  3. 用 YOLO11m 训练（200 轮，适中增强）
  4. 导出 model/pretrained_ship.pt 作为预训练权重
  5. 后续在 train.py 中将 PRETRAINED 指向它即可

用法:
  python model/pretrain_ship.py
"""

from ultralytics import YOLO
import torch
import os
import shutil
import random
import math
from pathlib import Path
from collections import defaultdict

# ========== 路径 ==========
BASE_DIR = Path(__file__).resolve().parent.parent  # PythonProject23/
SRC_DIR = Path(r"D:\BaiduNetdiskDownload\labelimg_all_modified")
DST_DIR = BASE_DIR / "model" / "ship_pretrain_data"

# 划分比例
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1  # 仅留作测试，不参与训练/验证

RANDOM_SEED = 42


def prepare_dataset():
    """
    从原数据拆分 train/val/test，复制到项目目录下。
    原数据为 2968 张全标注图（4 类舰船）。
    """
    print("=" * 60)
    print("准备数据集: 拆分 train/val/test")
    print("=" * 60)

    src_img = SRC_DIR / "images"
    src_lbl = SRC_DIR / "labels"

    # 收集所有有标注的图片（.txt 和 .bmp 配对）
    label_files = sorted([
        f for f in os.listdir(src_lbl)
        if f.endswith('.txt') and f != 'classes.txt'
    ])

    pairs = []
    for lf in label_files:
        stem = os.path.splitext(lf)[0]
        # 检查对应图片是否存在（.bmp 或 .jpg）
        for ext in ['.bmp', '.jpg', '.jpeg', '.png']:
            img_path = src_img / (stem + ext)
            if img_path.exists():
                pairs.append((stem + ext, lf))
                break

    print(f"  找到 {len(pairs)} 对 图片+标注")

    # 打乱并划分
    random.seed(RANDOM_SEED)
    random.shuffle(pairs)

    n = len(pairs)
    n_train = int(n * TRAIN_RATIO)
    n_val = int(n * VAL_RATIO)

    splits = {
        "train": pairs[:n_train],
        "val": pairs[n_train:n_train + n_val],
        "test": pairs[n_train + n_val:],
    }

    # 创建目录并复制文件
    for split_name, split_pairs in splits.items():
        dst_img_dir = DST_DIR / "images" / split_name
        dst_lbl_dir = DST_DIR / "labels" / split_name
        dst_img_dir.mkdir(parents=True, exist_ok=True)
        dst_lbl_dir.mkdir(parents=True, exist_ok=True)

        for img_name, lbl_name in split_pairs:
            shutil.copy2(src_img / img_name, dst_img_dir / img_name)
            shutil.copy2(src_lbl / lbl_name, dst_lbl_dir / lbl_name)

        print(f"  {split_name}: {len(split_pairs)} 张")

    # 写入 dataset.yaml
    yaml_path = DST_DIR / "dataset.yaml"
    yaml_content = f"""# 舰船预训练数据集 (4 类) — 自动拆分
# 来源: {SRC_DIR}

path: {DST_DIR.as_posix()}
train: images/train
val: images/val

nc: 4

names:
  0: HM
  1: LQS
  2: QHS
  3: MS
"""
    with open(yaml_path, 'w', encoding='utf-8') as f:
        f.write(yaml_content)
    print(f"  配置文件: {yaml_path}")
    print(f"  数据集就绪: {DST_DIR}")
    return yaml_path


if __name__ == "__main__":
    # ========== 准备数据 ==========
    data_yaml = prepare_dataset()

    # ========== 超参数 ==========
    PRETRAINED = "yolo11m.pt"
    EPOCHS = 200
    BATCH = 8
    IMSZ = 640
    WORKERS = 4
    DEVICE = 0
    PROJECT = "model"
    NAME = "pretrained_ship"
    PATIENCE = 30
    LR = 0.001
    OPTIMIZER = "AdamW"

    # ========== 检查 GPU ==========
    if torch.cuda.is_available():
        print(f"\nGPU: {torch.cuda.get_device_name(0)}")
        print(f"显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    else:
        print("\n警告: 未检测到 GPU")

    print(f"模型: YOLO11m | 预训练: {PRETRAINED}")
    print(f"保存到: {PROJECT}/{NAME}/")

    # ========== 加载模型 ==========
    print(f"\n加载 YOLO11m 预训练权重: {PRETRAINED}")
    model = YOLO(PRETRAINED)

    # ========== 训练 ==========
    results = model.train(
        data=str(data_yaml),
        epochs=EPOCHS,
        batch=BATCH,
        imgsz=IMSZ,
        workers=WORKERS,
        device=DEVICE,
        project=PROJECT,
        name=NAME,
        exist_ok=True,
        pretrained=True,
        optimizer=OPTIMIZER,
        lr0=LR,
        patience=PATIENCE,
        amp=True,
        fraction=1.0,
        cache=0.5,
        # ---- 数据增强（适中） ----
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=0.0,
        translate=0.1,
        scale=0.5,
        shear=0.0,
        perspective=0.0,
        flipud=0.0,
        fliplr=0.5,
        mosaic=0.5,
        mixup=0.0,
        copy_paste=0.0,
        close_mosaic=10,
        val=True,
        plots=True,
    )

    # ========== 导出预训练权重 ==========
    best_path = os.path.join(PROJECT, NAME, "weights", "best.pt")
    if os.path.exists(best_path):
        dst = str(BASE_DIR / "model" / "pretrained_ship.pt")
        shutil.copy(best_path, dst)
        print(f"\n✅ 预训练权重已导出: {dst}")
        print(f"   在 train.py 中将 PRETRAINED 改为:")
        print(f'     PRETRAINED = r"{dst}"')
        print(f"   即可用于比赛数据训练")

    print("预训练完成!")
