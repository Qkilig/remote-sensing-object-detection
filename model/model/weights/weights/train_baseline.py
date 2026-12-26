"""Baseline 训练脚本 (无 Plan-A 增强) — 用于 A/B 对比

用法:
  python train_baseline.py --data <dataset.yaml> [--epochs 200] [--batch 16]
"""
import argparse
from ultralytics import YOLO


def main():
    p = argparse.ArgumentParser(description="Baseline 训练 (无 Plan-A 稀有类 Copy-Paste)")
    p.add_argument("--data", default=r"D:\Competition\Challenge\数据集\data\dataset.yaml", help="数据集 yaml")
    p.add_argument("--model", default="yolo11m.pt", help="预训练权重 (GPU 机器上需有 yolo11m.pt)")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--project", default="runs/planA_ab")
    p.add_argument("--name", default="baseline")
    p.add_argument("--device", default=None, help="如 0,1 或 cpu")
    args = p.parse_args()

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=args.project,
        name=args.name,
        device=args.device,
        # 与 data2 全量增强一致的增强配置
        mosaic=1.0,
        mixup=0.0,
        copy_paste=0.0,
        # Plan-A 增强关闭
        rare_copy_paste=0.0,
    )


if __name__ == "__main__":
    main()
