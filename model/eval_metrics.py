"""
模型评估脚本 — 在 data2 的 test / val 集上计算精确指标 (mAP / P / R / 每类 AP)

用法:
  python model/eval_metrics.py --model <权重路径>                  # test 集 (默认)
  python model/eval_metrics.py --model <权重路径> --split val      # val 集
  python model/eval_metrics.py                                     # 用脚本内默认权重

说明:
  不传 conf, ultralytics 默认 conf=0.001, 才能算出完整 PR 曲线与真实 mAP。
"""

import argparse
import os

from ultralytics import YOLO

# ========== 路径 ==========
ROOT = r"D:\Kilig\PycharmProjects\PythonProject23"
MODEL_PATH = os.path.join(ROOT, r"model\model\weights\weights\best.pt")
DATA_YAML = os.path.join(ROOT, r"data2\data\dataset.yaml")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="YOLO 指标评估 (mAP/P/R)")
    parser.add_argument("--model", default=MODEL_PATH, help="模型权重路径")
    parser.add_argument("--data", default=DATA_YAML, help="数据集 yaml 路径")
    parser.add_argument("--split", default="test", choices=["val", "test"],
                        help="评估划分 (默认 test)")
    parser.add_argument("--imgsz", type=int, default=640, help="推理尺寸")
    parser.add_argument("--batch", type=int, default=8, help="批大小")
    parser.add_argument("--iou", type=float, default=0.7, help="NMS IoU 阈值")
    args = parser.parse_args()

    print(f"权重:   {args.model}")
    print(f"数据集: {args.data}  (split={args.split})")
    print("=" * 72)

    model = YOLO(args.model)
    # 注意: 不指定 conf, val 默认 conf=0.001, 才能算出完整 PR 曲线与真实 mAP
    metrics = model.val(data=args.data, split=args.split,
                        imgsz=args.imgsz, batch=args.batch, iou=args.iou,
                        verbose=False)

    box = metrics.box
    print("\n【总体指标】")
    print(f"  Precision (P): {box.mp:.4f}")
    print(f"  Recall    (R): {box.mr:.4f}")
    print(f"  mAP@50-95:     {box.map:.4f}")
    print(f"  mAP@50:        {box.map50:.4f}")
    print(f"  mAP@75:        {box.map75:.4f}")

    print("\n【各类指标】 (P / R / mAP50 / mAP50-95)")
    print(f"  {'类别':<12s} {'P':>8s} {'R':>8s} {'mAP50':>8s} {'mAP50-95':>9s}")
    names = metrics.names
    # 注意: box.p / box.r / box.ap50 / box.ap 长度均为“有实例的类别数”, 与 ap_class_index 一一对应;
    # 而 box.maps 长度是全部类别数 nc, 且缺类位置填的是总体 mAP, 不能用位置 i 去取。
    for i, ci in enumerate(box.ap_class_index):
        print(f"  {names[ci]:<12s} {box.p[i]:8.4f} {box.r[i]:8.4f} "
              f"{box.ap50[i]:8.4f} {box.ap[i]:9.4f}")
    print("=" * 72)
