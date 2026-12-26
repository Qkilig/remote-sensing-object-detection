"""
多模型批量评估脚本 — 在 data2 test 集上统一测试对比 5 个模型的 best.pt

对应 model_comparison.png 中前 5 个模型:
  1. YOLO11m (文档改进)        -> weights15   (279 epochs)
  2. YOLO11m + 舰船预训练      -> weights115  (196 epochs)
  3. YOLOv8m                   -> weights12   (280 epochs)
  4. YOLO11m + data2全量增强   -> weights116  (225 epochs)
  5. YOLO11m + 全量增强        -> weights110  (216 epochs)

用法:
  python model/compare_top5.py
"""

import os
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from ultralytics import YOLO

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial"]
plt.rcParams["axes.unicode_minus"] = False

# ========== 配置 ==========
ROOT = r"D:\Kilig\PycharmProjects\PythonProject23"
DATA_YAML = os.path.join(ROOT, r"data2\data\dataset.yaml")
SPLIT = "test"
IMGSZ = 640
BATCH = 8
# 自动选择设备: 有 CUDA 用 GPU, 否则回退 CPU (当前 torch 为 2.9.0+cpu)
DEVICE = 0 if torch.cuda.is_available() else "cpu"
RESULTS_CSV = os.path.join(ROOT, r"model\top5_compare.csv")
RESULTS_PNG = os.path.join(ROOT, r"model\top5_compare.png")

# 模型名 -> 权重目录
MODELS = [
    ("YOLO11m(文档改进)", r"model\model\weights15\weights\best.pt"),
    ("YOLO11m+舰船预训练", r"model\model\weights115\weights\best.pt"),
    ("YOLOv8m", r"model\model\weights12\weights\best.pt"),
    ("YOLO11m+data2全量增强", r"model\model\weights116\weights\best.pt"),
    ("YOLO11m+全量增强", r"model\model\weights110\weights\best.pt"),
]


def evaluate(weights_path):
    """评估单个权重, 返回总体指标 + 各类 mAP50-95 字典"""
    model = YOLO(weights_path)
    t0 = time.time()
    metrics = model.val(data=DATA_YAML, split=SPLIT, imgsz=IMGSZ,
                        batch=BATCH, device=DEVICE, verbose=False)
    elapsed = time.time() - t0
    box = metrics.box
    per_class = {metrics.names[ci]: float(m)
                 for ci, m in zip(box.ap_class_index, box.ap)}
    overall = {
        "P": float(box.mp), "R": float(box.mr),
        "mAP50": float(box.map50), "mAP75": float(box.map75),
        "mAP50-95": float(box.map),
    }
    return overall, per_class, elapsed


if __name__ == "__main__":
    all_overall = {}
    all_per_class = {}
    times = {}

    # ========== 逐个评估 ==========
    for name, rel_path in MODELS:
        weights = os.path.join(ROOT, rel_path)
        if not os.path.exists(weights):
            print(f"[跳过] {name}: 权重不存在 {weights}")
            continue
        print("\n" + "=" * 70)
        print(f"评估: {name}  ({weights})")
        overall, per_class, elapsed = evaluate(weights)
        all_overall[name] = overall
        all_per_class[name] = per_class
        times[name] = elapsed
        print(f"  P={overall['P']:.4f}  R={overall['R']:.4f}  "
              f"mAP50={overall['mAP50']:.4f}  mAP75={overall['mAP75']:.4f}  "
              f"mAP50-95={overall['mAP50-95']:.4f}  ({elapsed:.1f}s)")

    if not all_overall:
        raise SystemExit("没有可评估的模型")

    # ========== 汇总表 ==========
    names = list(all_overall.keys())
    metric_keys = ["P", "R", "mAP50", "mAP75", "mAP50-95"]

    print("\n" + "=" * 70)
    print(f"【汇总】 split={SPLIT}")
    header = f"  {'模型':<22s}" + "".join(f"{k:>10s}" for k in metric_keys)
    print(header)
    print("  " + "-" * (22 + 10 * len(metric_keys)))
    for name in names:
        row = f"  {name:<22s}" + "".join(
            f"{all_overall[name][k]:10.4f}" for k in metric_keys)
        print(row)
    print("=" * 70)

    best = max(names, key=lambda n: all_overall[n]["mAP50-95"])
    print(f"\n★ 综合最佳 (mAP50-95): {best} = {all_overall[best]['mAP50-95']:.4f}")

    # ========== 保存 CSV ==========
    with open(RESULTS_CSV, "w", encoding="utf-8-sig") as f:
        f.write("模型," + ",".join(metric_keys) + ",耗时(s)\n")
        for name in names:
            f.write(name + "," + ",".join(
                f"{all_overall[name][k]:.4f}" for k in metric_keys)
                + f",{times[name]:.1f}\n")
    print(f"CSV 已保存: {RESULTS_CSV}")

    # ========== 绘图: 5 模型四项指标对比 ==========
    x = np.arange(len(names))
    width = 0.2
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(13, 9), gridspec_kw={"height_ratios": [3, 1.6]})

    colors = {"mAP50-95": "#4C72B0", "mAP50": "#8172B2",
              "P": "#C44E52", "R": "#55A868"}
    for i, k in enumerate(["mAP50-95", "mAP50", "P", "R"]):
        vals = [all_overall[n][k] for n in names]
        bars = ax1.bar(x + (i - 1.5) * width, vals, width,
                       label=k, color=colors[k])
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2, v + 0.003, f"{v:.3f}",
                     ha="center", fontsize=8)

    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=12, ha="right", fontsize=10)
    ax1.set_ylim(0.6, 1.05)
    ax1.set_ylabel("Score")
    ax1.set_title(f"Top-5 模型对比  (split={SPLIT}, imgsz={IMGSZ})", fontsize=13)
    ax1.legend(loc="lower right", fontsize=9)
    ax1.grid(axis="y", alpha=0.3)

    # 下: 各类别 mAP50-95 对比 (所有类别并集)
    all_classes = sorted({c for pc in all_per_class.values() for c in pc})
    x2 = np.arange(len(all_classes))
    w2 = 0.8 / len(names)
    for i, name in enumerate(names):
        vals = [all_per_class[name].get(c, 0) for c in all_classes]
        ax2.bar(x2 + (i - (len(names) - 1) / 2) * w2, vals, w2, label=name)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(all_classes, rotation=60, ha="right", fontsize=8)
    ax2.set_ylabel("mAP50-95")
    ax2.set_title("各类别 mAP50-95 对比", fontsize=11)
    ax2.legend(fontsize=8, loc="lower right")
    ax2.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(RESULTS_PNG, dpi=150)
    print(f"对比图已保存: {RESULTS_PNG}")
