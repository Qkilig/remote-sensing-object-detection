import json
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

# ===== 数据 =====
models = [
    'YOLO11m\n(w/增强)',
    'YOLOv8s',
    'YOLOv12s\n(无增强)',
    'YOLO11s\n(无增强)',
    'YOLO11n\n(无增强)',
    'Faster R-CNN\n+ RSP',
]

mAP50  = [0.9356, 0.9356, 0.9217, 0.9247, 0.9267, 0.8830]
mAP95  = [0.7701, 0.7650, 0.7511, 0.7598, 0.7508, 0.6765]
sizes  = [38.7, 21.5, 17.9, 18.3, 5.2, 158.5]
epochs = [198, 180, 144, 187, 199, 72]
precisions = [0.9344, 0.9485, 0.9438, 0.9410, 0.9214, 0.0]
recalls = [0.9027, 0.8973, 0.8874, 0.8877, 0.8955, 0.0]

x = np.arange(len(models))
w = 0.35

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 10), gridspec_kw={'height_ratios': [2, 1]})

# === 上：mAP 柱状图 ===
bars1 = ax1.bar(x - w/2, mAP50, w, label='mAP@50', color='#2196F3', edgecolor='white', linewidth=0.5)
bars2 = ax1.bar(x + w/2, mAP95, w, label='mAP@50:95', color='#FF9800', edgecolor='white', linewidth=0.5)

for bar, v in zip(bars1, mAP50):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
             f'{v:.4f}', ha='center', va='bottom', fontsize=9, fontweight='bold', color='#1565C0')
for bar, v in zip(bars2, mAP95):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
             f'{v:.4f}', ha='center', va='bottom', fontsize=9, fontweight='bold', color='#E65100')

# 标注 Faster R-CNN 差距
ax1.annotate(f'↓ {0.9356-0.8830:.3f}', (x[5], 0.89),
             textcoords="offset points", xytext=(20, 10),
             fontsize=9, color='red', fontweight='bold',
             arrowprops=dict(arrowstyle='->', color='red', lw=1.5))

ax1.set_ylabel('mAP', fontsize=12)
ax1.set_title('各模型检测精度对比', fontsize=15, fontweight='bold')
ax1.set_xticks(x)
ax1.set_xticklabels(models, fontsize=10)
ax1.set_ylim(0.55, 1.0)
ax1.legend(fontsize=11, loc='lower right')
ax1.grid(True, axis='y', alpha=0.3)

# === 下：模型大小 + 训练轮数 ===
color1 = '#4CAF50'
color2 = '#9C27B0'

ax3 = ax2  # reuse
ax3_twin = ax3.twinx()

bars_sz = ax3.bar(x - w/2, sizes, w, label='模型大小 (MB)', color=color1, edgecolor='white', linewidth=0.5)
bars_ep = ax3_twin.bar(x + w/2, epochs, w, label='训练轮数', color=color2, edgecolor='white', linewidth=0.5)

for bar, v in zip(bars_sz, sizes):
    ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
             f'{v}MB', ha='center', va='bottom', fontsize=9, fontweight='bold', color=color1)
for bar, v in zip(bars_ep, epochs):
    ax3_twin.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
             f'{v}ep', ha='center', va='bottom', fontsize=9, fontweight='bold', color=color2)

ax3.set_ylabel('模型大小 (MB)', fontsize=12, color=color1)
ax3_twin.set_ylabel('训练轮数', fontsize=12, color=color2)
ax3.set_title('模型大小与训练轮数对比', fontsize=15, fontweight='bold')
ax3.set_xticks(x)
ax3.set_xticklabels(models, fontsize=10)
ax3.set_ylim(0, 190)
ax3_twin.set_ylim(0, 260)

# 合并图例
lines1, labels1 = ax3.get_legend_handles_labels()
lines2, labels2 = ax3_twin.get_legend_handles_labels()
ax3.legend(lines1 + lines2, labels1 + labels2, fontsize=11, loc='upper left')
ax3.grid(True, axis='y', alpha=0.3)

# 标注 Faster R-CNN 的 158.5MB
ax3.annotate(f'{158.5}MB\n(含 backbone\n+ head)', (x[5], 158.5),
             textcoords="offset points", xytext=(25, -20),
             fontsize=8, color='#2E7D32', ha='center',
             bbox=dict(boxstyle='round,pad=0.3', facecolor='#E8F5E9', alpha=0.8))

plt.suptitle('YOLO vs Faster R-CNN + RSP 模型综合对比', fontsize=16, fontweight='bold', y=1.01)
plt.tight_layout()
out_path = 'model/faster_rcnn_rsp/model_comparison.png'
plt.savefig(out_path, dpi=200, bbox_inches='tight')
print(f'对比图已保存: {out_path}')
