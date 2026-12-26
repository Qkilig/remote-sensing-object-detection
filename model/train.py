"""
YOLO11 训练脚本 - 光学遥感卫星陆上目标检测
数据集: 基于不均衡小样本学习
"""

from ultralytics import YOLO
import torch
import os
import re
from pathlib import Path
from datetime import datetime

# ========== 路径（自动适配，不用管当前目录） ==========
BASE_DIR = Path(__file__).resolve().parent.parent  # PythonProject23/

MODEL_NAME = "yolo11m"          # 模型型号
PRETRAINED = str(BASE_DIR / "model" / "yolo11m.pt")  # YOLO11m官方预训练权重
DATA_YAML = str(BASE_DIR / "data2" / "data" / "dataset.yaml")  # 数据集配置（25类+重标注+预训练舰船）
EPOCHS = 300                     # 训练轮数
BATCH = 8                        # 批次大小（RTX4060 8GB显存，16会OOM）
IMSZ = 640                       # 输入图像尺寸（保持标准尺寸）
WORKERS = 4                      # 数据加载线程数
DEVICE = 0                       # GPU设备号 (0=第一张显卡)
PROJECT = "model"                # 保存路径

# ===== 自动生成序号名称（weights1（yolo11n 未）、weights2……） =====
PROJECT_PATH = BASE_DIR / PROJECT
os.makedirs(str(PROJECT_PATH), exist_ok=True)
existing = [d.name for d in PROJECT_PATH.iterdir() if d.is_dir()]
run_nums = [
    int(re.search(r"weights(\d+)$", d).group(1))
    for d in existing if re.match(r"weights\d+$", d)
]
next_num = max(run_nums) + 1 if run_nums else 1
NAME = f"weights{next_num}"
print(f"本次保存为: {PROJECT}/{NAME}/")
PATIENCE = 30                    # Early stopping 等待轮数
LR = 0.001                       # 初始学习率
OPTIMIZER = "AdamW"              # 优化器
FRACTION = 1.0                   # 每轮用全部数据（提升召回率）

if __name__ == "__main__":
    # ========== 检查GPU ==========
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    else:
        print("警告: 未检测到GPU，将使用CPU训练（极慢）")

    # ========== 加载模型 ==========
    if os.path.exists(PRETRAINED):
        print(f"加载预训练权重: {PRETRAINED}")
        model = YOLO(PRETRAINED)
    else:
        print(f"下载 {MODEL_NAME} 预训练权重...")
        model = YOLO(f"{MODEL_NAME}.pt")

    # ========== 训练 ==========
    results = model.train(
        data=DATA_YAML,
        epochs=EPOCHS,
        batch=BATCH,
        imgsz=IMSZ,
        workers=WORKERS,
        device=DEVICE,
        project=PROJECT,
        name=NAME,
        exist_ok=False,               # 不覆盖已有结果
        pretrained=True,
        optimizer=OPTIMIZER,
        lr0=LR,
        patience=PATIENCE,
        amp=True,                      # 混合精度训练（FP16，省显存）
        fraction=FRACTION,             # 每轮用全部数据
        cache=0.5,                     # 缓存50%数据到内存（16GB内存够用）
        # ---- 数据增强（全量开启） ----
        mosaic=1.0,                    # Mosaic拼接增强
        copy_paste=0.3,                # Copy-Paste 增强
        scale=0.36,                    # 缩放增强
        hsv_h=0.015,                   # 色调增强
        hsv_s=0.7,                     # 饱和度增强
        hsv_v=0.4,                     # 明度增强
        degrees=10.0,                  # 旋转增强
        translate=0.1,                 # 平移增强
        fliplr=0.5,                    # 水平翻转
        mixup=0.1,                     # MixUp 增强
        close_mosaic=10,               # 最后10轮关闭Mosaic
        val=True,                      # 每轮验证
        plots=True,                    # 生成训练曲线
    )

    # ========== 导出最佳模型 ==========
    best_path = os.path.join(PROJECT, NAME, "weights", "best.pt")
    if os.path.exists(best_path):
        print(f"\n最佳模型: {best_path}")
        # 导出为ONNX（便于部署）
        model.export(format="onnx", half=True)
        print("已导出 best.onnx (FP16)")

    print("训练完成!")
