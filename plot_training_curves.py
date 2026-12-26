import json
import matplotlib.pyplot as plt
import matplotlib
import numpy as np
from pathlib import Path

matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

log_path = Path("model/faster_rcnn_rsp/training_log.json")
with open(log_path) as f:
    log = json.load(f)

losses = log["train_losses"]
metrics = log["val_metrics"]
best_map = log["best_map"]

total_epochs = len(losses)
epochs = list(range(1, total_epochs + 1))

# 验证集 epoch 映射：epoch 2, 4, 5, 6, ...
val_epochs = []
val_idx = 0
for ep in range(1, total_epochs + 1):
    if ep >= 5 or ep % 2 == 0:
        if val_idx < len(metrics):
            val_epochs.append(ep)
            val_idx += 1

mAP = [m["mAP"] for m in metrics]
mAP_50 = [m["mAP_50"] for m in metrics]
mAP_75 = [m["mAP_75"] for m in metrics]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# ======== 左侧：Loss 曲线 ========
ax1.plot(epochs, losses, 'b-o', markersize=3, linewidth=1.2, label='Training Loss')

# 标注 LR 下降点
lr_drop_epoch = None
for i in range(1, len(losses)):
    if losses[i] < losses[i-1] * 0.75:
        lr_drop_epoch = i + 1  # 1-based epoch
        ax1.axvline(x=lr_drop_epoch, color='orange', linestyle='--', alpha=0.6, linewidth=1)
        ax1.annotate(f'LR=0.0005\n↓', (lr_drop_epoch, losses[i]),
                     textcoords="offset points", xytext=(10, 10),
                     fontsize=9, color='orange', fontweight='bold')
        break

# 标注关键损失值
annotate_indices = [0]
for i in [total_epochs // 4, total_epochs // 2, total_epochs * 3 // 4, total_epochs - 1]:
    if i < total_epochs:
        annotate_indices.append(i)
annotate_indices = sorted(set(annotate_indices))
for i in annotate_indices:
    ax1.annotate(f"{losses[i]:.3f}", (epochs[i], losses[i]),
                 textcoords="offset points", xytext=(0, -14), fontsize=8, ha='center')

ax1.set_xlabel("Epoch", fontsize=12)
ax1.set_ylabel("Loss", fontsize=12)
ax1.set_title("Training Loss", fontsize=14, fontweight='bold')
ax1.grid(True, alpha=0.3)
ax1.legend(fontsize=10)
ax1.set_xlim(0, total_epochs + 2)

# ======== 右侧：mAP 曲线 ========
ax2.plot(val_epochs, mAP, 'r-o', markersize=4, linewidth=1.5, label="mAP")
ax2.plot(val_epochs, mAP_50, 'g-s', markersize=4, linewidth=1.5, label="mAP@50")
ax2.plot(val_epochs, mAP_75, 'm-^', markersize=4, linewidth=1.5, label="mAP@75")

# 最佳 mAP 水平线
best_idx = mAP.index(max(mAP))
ax2.axhline(y=best_map, color='r', linestyle='--', alpha=0.4, linewidth=1)
ax2.annotate(f"Best mAP={best_map:.4f}", (val_epochs[best_idx], best_map),
             textcoords="offset points", xytext=(15, 5), fontsize=9, color='r',
             fontweight='bold',
             arrowprops=dict(arrowstyle='->', color='r', lw=1.2))

# 标注 LR 下降区
if lr_drop_epoch and lr_drop_epoch <= max(val_epochs):
    ax2.axvline(x=lr_drop_epoch, color='orange', linestyle='--', alpha=0.4, linewidth=1)
    ax2.text(lr_drop_epoch, ax2.get_ylim()[1] * 0.95, 'LR ↓', fontsize=8, color='orange', ha='left')

ax2.set_xlabel("Epoch", fontsize=12)
ax2.set_ylabel("mAP", fontsize=12)
ax2.set_title("Validation Metrics", fontsize=14, fontweight='bold')
ax2.grid(True, alpha=0.3)
ax2.legend(fontsize=11)

# 结果文本框
textstr = f"Best Results:\nmAP    = {best_map:.4f}\nmAP@50 = {max(mAP_50):.4f}\nmAP@75 = {max(mAP_75):.4f}"
props = dict(boxstyle='round', facecolor='wheat', alpha=0.85)
ax2.text(0.03, 0.97, textstr, transform=ax2.transAxes, fontsize=10,
         verticalalignment='top', bbox=props)

plt.suptitle("Faster R-CNN + RSP-ResNet-50 完整训练曲线 (epochs 1-72, EarlyStop @72)",
             fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
out_path = Path("model/faster_rcnn_rsp/training_curves.png")
plt.savefig(out_path, dpi=200, bbox_inches='tight')
print(f"曲线图已保存到: {out_path}")
