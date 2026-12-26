"""
评估 + 绘图脚本 — 在 data2 test 集上评估并生成各类指标柱状图

用法:
  python model/plot_eval_metrics.py                     # 默认评估 weights/weights/best.pt
  python model/plot_eval_metrics.py --model <权重路径>   # 指定权重
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ultralytics import YOLO

# 让 matplotlib 正常显示中文
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial"]
plt.rcParams["axes.unicode_minus"] = False

# ========== 路径 ==========
ROOT = r"D:\Kilig\PycharmProjects\PythonProject23"
MODEL_PATH = os.path.join(ROOT, r"model\model\weights\weights\best.pt")
DATA_YAML = os.path.join(ROOT, r"data2\data\dataset.yaml")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="评估并绘制各类指标柱状图")
    parser.add_argument("--model", default=MODEL_PATH, help="模型权重路径")
    parser.add_argument("--data", default=DATA_YAML, help="数据集 yaml 路径")
    parser.add_argument("--split", default="test", choices=["val", "test"],
                        help="评估划分 (默认 test)")
    parser.add_argument("--imgsz", type=int, default=640, help="推理尺寸")
    parser.add_argument("--batch", type=int, default=8, help="批大小")
    parser.add_argument("--output", default=os.path.join(ROOT, r"model\eval_metrics_plot.png"),
                        help="图片保存路径")
    args = parser.parse_args()

    # ========== 评估 ==========
    print(f"权重: {args.model}")
    model = YOLO(args.model)
    metrics = model.val(data=args.data, split=args.split,
                        imgsz=args.imgsz, batch=args.batch, verbose=False)
    box = metrics.box
    names = metrics.names

    cls_names = [names[ci] for ci in box.ap_class_index]
    p = box.p
    r = box.r
    ap50 = box.ap50
    ap5095 = box.ap  # 每个实际出现类别的 mAP50-95 (与 ap_class_index 对齐)

    print(f"\n总体: P={box.mp:.4f} R={box.mr:.4f} mAP50={box.map50:.4f} "
          f"mAP50-95={box.map:.4f}")

    # ========== 绘图 ==========
    n = len(cls_names)
    x = np.arange(n)
    width = 0.2

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(max(14, n * 0.55), 10),
        gridspec_kw={"height_ratios": [3, 1.2]})

    # 上: 各类别四项指标分组柱状图
    ax1.bar(x - 1.5 * width, p, width, label="Precision", color="#4C72B0")
    ax1.bar(x - 0.5 * width, r, width, label="Recall", color="#55A868")
    ax1.bar(x + 0.5 * width, ap50, width, label="mAP@50", color="#C44E52")
    ax1.bar(x + 1.5 * width, ap5095, width, label="mAP@50-95", color="#8172B2")

    # 总体均值参考线
    for val, c in [(box.mp, "#4C72B0"), (box.mr, "#55A868"),
                   (box.map50, "#C44E52"), (box.map, "#8172B2")]:
        ax1.axhline(val, color=c, linestyle="--", linewidth=1, alpha=0.5)

    ax1.set_xticks(x)
    ax1.set_xticklabels(cls_names, rotation=45, ha="right", fontsize=9)
    ax1.set_ylim(0.5, 1.05)
    ax1.set_ylabel("Score")
    ax1.set_title(f"Per-class Metrics  (split={args.split}, "
                  f"{len(box.ap_class_index)} classes, "
                  f"mAP@50={box.map50:.4f}, mAP@50-95={box.map:.4f})",
                  fontsize=12)
    ax1.legend(loc="lower right", fontsize=9)
    ax1.grid(axis="y", alpha=0.3)

    # 下: 各类别 mAP@50-95 排序条形图
    order = np.argsort(ap5095)
    ax2.barh(x, ap5095[order], color="#8172B2", alpha=0.85)
    ax2.set_yticks(x)
    ax2.set_yticklabels([cls_names[i] for i in order], fontsize=9)
    ax2.set_xlabel("mAP@50-95")
    ax2.set_xlim(0.5, 1.0)
    ax2.set_title("Per-class mAP@50-95 (sorted)", fontsize=11)
    ax2.grid(axis="x", alpha=0.3)

    fig.suptitle(os.path.basename(os.path.dirname(args.model)) +
                 " / best.pt  Evaluation", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(args.output, dpi=150)
    print(f"图表已保存: {args.output}")
