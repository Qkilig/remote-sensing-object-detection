import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import numpy as np
from pathlib import Path

matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

BASE = Path("model/model")

models = [
    ("weights1",              "YOLO11m (w/数据增强)"),
    ("weights12",             "YOLOv8m"),
    ("weights13",             "YOLOv8s"),
    ("weights13（yolov12s 未）", "YOLOv12s (无增强)"),
    ("weights14（yolo11s 未）",  "YOLO11s (无增强)"),
    ("weights1（yolo11n 未）",  "YOLO11n (无增强)"),
]

for dirname, model_name in models:
    csv_path = BASE / dirname / "results.csv"
    if not csv_path.exists():
        print(f"[SKIP] {csv_path} not found")
        continue

    df = pd.read_csv(csv_path)
    epochs = df["epoch"].values

    # 计算总损失
    train_total = df["train/box_loss"] + df["train/cls_loss"] + df["train/dfl_loss"]
    val_total   = df["val/box_loss"]   + df["val/cls_loss"]   + df["val/dfl_loss"]

    # 找到最小验证损失
    min_val_idx = val_total.idxmin()
    min_val_epoch = epochs[min_val_idx]
    min_val_loss = val_total[min_val_idx]

    fig, ax = plt.subplots(figsize=(10, 6))
    fig.patch.set_facecolor('#FAFAFA')
    ax.set_facecolor('#FAFAFA')

    # 绘制 Train Total Loss
    ax.plot(epochs, train_total, color='#2E7D32', linewidth=1.5, label='Train Total Loss', zorder=3)
    ax.fill_between(epochs, 0, train_total, color='#A5D6A7', alpha=0.25, zorder=1)

    # 绘制 Val Total Loss
    ax.plot(epochs, val_total, color='#E65100', linewidth=1.5, label='Val Total Loss', zorder=3)
    ax.fill_between(epochs, 0, val_total, color='#FFCC80', alpha=0.25, zorder=1)

    # 标注最小验证损失
    ax.scatter([min_val_epoch], [min_val_loss], color='red', s=40, zorder=5, edgecolors='darkred', linewidth=0.8)
    ax.annotate(f'Min Val Loss: {min_val_loss:.3f} (epoch {int(min_val_epoch)})',
                xy=(min_val_epoch, min_val_loss),
                xytext=(min_val_epoch + len(epochs)*0.1, min_val_loss * 1.15),
                fontsize=10, color='#E65100', fontweight='bold',
                arrowprops=dict(arrowstyle='->', color='#E65100', lw=1.5),
                bbox=dict(boxstyle='round,pad=0.3', facecolor='#FFF3E0', alpha=0.9))

    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Total Loss (box + cls + dfl)', fontsize=11)
    ax.set_title(f'{model_name} Training & Validation Total Loss Curve', fontsize=13, fontweight='bold')
    ax.legend(fontsize=11, loc='upper right')
    ax.grid(True, alpha=0.25, linestyle='--')
    ax.set_xlim(0, len(epochs) + 5)
    ax.set_ylim(0, max(train_total.max(), val_total.max()) * 1.2)

    plt.tight_layout()
    out_path = BASE / dirname / "total_loss_curve.png"
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f'[OK] {model_name} -> {out_path}')

print("\n=== 所有总损失曲线已生成 ===")
