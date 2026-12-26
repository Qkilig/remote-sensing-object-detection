"""Plan-A 训练脚本 (稀有类 + 小目标双偏置 Copy-Paste) — 用于 A/B 对比

用法:
  python train_planA.py --data <dataset.yaml> [--epochs 200] [--batch 16]

前提: 使用已修改的 ultralytics-main 源码 (含 RareCopyPaste 增强)。
"""
import argparse
from ultralytics import YOLO


def main():
    p = argparse.ArgumentParser(description="Plan-A 训练 (稀有类+小目标 Copy-Paste)")
    p.add_argument("--data", default=r"D:\Competition\Challenge\数据集\data\dataset.yaml", help="数据集 yaml")
    p.add_argument("--model", default="yolo11m.pt", help="预训练权重 (GPU 机器上需有 yolo11m.pt)")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--project", default="runs/planA_ab")
    p.add_argument("--name", default="planA")
    p.add_argument("--device", default=None, help="如 0,1 或 cpu")
    p.add_argument("--rare_p", type=float, default=0.5, help="Plan-A 增强概率")
    p.add_argument("--rare_power", type=float, default=1.0, help="稀有类权重指数")
    p.add_argument("--small_thr", type=float, default=900.0, help="小目标面积阈值 (px^2)")
    p.add_argument("--scale_range", default="1.0,1.6", help="小目标放大范围")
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
        # ===== Plan-A 稀有类 + 小目标双偏置 Copy-Paste =====
        rare_copy_paste=args.rare_p,
        rare_power=args.rare_power,
        rare_small_thr=args.small_thr,
        rare_scale_range=args.scale_range,
        rare_ioa=0.3,
        rare_n_donors=1,
    )


if __name__ == "__main__":
    main()
