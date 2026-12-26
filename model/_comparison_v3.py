import csv
import matplotlib.pyplot as plt
import os

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ========== 读取三个实验的 results.csv ==========
experiments = {
    'weights1\n(yolo11n 基线)': r'D:\Kilig\PycharmProjects\PythonProject23\model\model\weights1（yolo11n 未）\results.csv',
    'weights114\n(yolo11n 基线)': r'D:\Kilig\PycharmProjects\PythonProject23\model\model\weights114\results.csv',
    'weights115\n(yolo11m+舰船预训练)': r'D:\Kilig\PycharmProjects\PythonProject23\model\model\weights115\results.csv',
}


def read_results(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    epochs = [int(float(r['epoch'])) for r in rows]
    mAP50 = [float(r['metrics/mAP50(B)']) for r in rows]
    mAP5095 = [float(r['metrics/mAP50-95(B)']) for r in rows]
    P = [float(r['metrics/precision(B)']) for r in rows]
    R = [float(r['metrics/recall(B)']) for r in rows]
    val_box = [float(r['val/box_loss']) for r in rows]
    val_cls = [float(r['val/cls_loss']) for r in rows]
    return epochs, mAP50, mAP5095, P, R, val_box, val_cls

data = {}
best_metrics = {}
for name, path in experiments.items():
    epochs, m50, m5095, p, r, vb, vc = read_results(path)
    data[name] = (epochs, m50, m5095, p, r, vb, vc)
    # 找最佳 mAP50-95
    best_idx = max(range(len(m5095)), key=lambda i: m5095[i])
    best_metrics[name] = {
        'mAP50': m50[best_idx],
        'mAP50-95': m5095[best_idx],
        'P': p[best_idx],
        'R': r[best_idx],
        'epoch': epochs[best_idx],
        'total': len(epochs),
    }

# ========== 输出文字对比表格 ==========
print(f'{"实验":<30} {"mAP50":>8} {"mAP50-95":>10} {"P":>8} {"R":>8} {"最佳轮":>6}')
print('-' * 70)
for name, m in best_metrics.items():
    label = name.replace('\n', ' ')
    print(f'{label:<30} {m["mAP50"]:>8.4f} {m["mAP50-95"]:>10.4f} {m["P"]:>8.4f} {m["R"]:>8.4f} {m["epoch"]:>4d}/{m["total"]}')

# ========== 绘图 ==========
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
fig.suptitle('YOLO 训练对比: weights1 vs weights114 vs weights115', fontsize=14, fontweight='bold')

colors = ['#2196F3', '#FF9800', '#4CAF50']
styles = ['-', '--', '-.']

# 1. mAP50
ax = axes[0, 0]
for i, (name, (epochs, m50, m5095, p, r, vb, vc)) in enumerate(data.items()):
    ax.plot(epochs, m50, color=colors[i], linestyle=styles[i], linewidth=1.5, label=name.replace('\n',' '))
ax.set_title('mAP50')
ax.set_xlabel('Epoch')
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)

# 2. mAP50-95
ax = axes[0, 1]
for i, (name, (epochs, m50, m5095, p, r, vb, vc)) in enumerate(data.items()):
    ax.plot(epochs, m5095, color=colors[i], linestyle=styles[i], linewidth=1.5, label=name.replace('\n',' '))
ax.set_title('mAP50-95')
ax.set_xlabel('Epoch')
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)

# 3. Precision & Recall
ax = axes[0, 2]
for i, (name, (epochs, m50, m5095, p, r, vb, vc)) in enumerate(data.items()):
    ax.plot(epochs, p, color=colors[i], linestyle='-', linewidth=1.2, alpha=0.7)
    ax.plot(epochs, r, color=colors[i], linestyle='--', linewidth=1.2, alpha=0.7)
# 图例
from matplotlib.lines import Line2D
legend_elements = []
for i, name in enumerate(data):
    legend_elements.append(Line2D([0], [0], color=colors[i], linestyle='-', label=name.replace('\n',' ')))
legend_elements.append(Line2D([0], [0], color='gray', linestyle='-', label='Precision (实线)'))
legend_elements.append(Line2D([0], [0], color='gray', linestyle='--', label='Recall (虚线)'))
ax.legend(handles=legend_elements, fontsize=7)
ax.set_title('Precision & Recall')
ax.set_xlabel('Epoch')
ax.grid(True, alpha=0.3)

# 4. val/box_loss
ax = axes[1, 0]
for i, (name, (epochs, m50, m5095, p, r, vb, vc)) in enumerate(data.items()):
    ax.plot(epochs, vb, color=colors[i], linestyle=styles[i], linewidth=1.5, label=name.replace('\n',' '))
ax.set_title('val/box_loss')
ax.set_xlabel('Epoch')
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)

# 5. val/cls_loss
ax = axes[1, 1]
for i, (name, (epochs, m50, m5095, p, r, vb, vc)) in enumerate(data.items()):
    ax.plot(epochs, vc, color=colors[i], linestyle=styles[i], linewidth=1.5, label=name.replace('\n',' '))
ax.set_title('val/cls_loss')
ax.set_xlabel('Epoch')
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)

# 6. 最终指标对比柱状图
ax = axes[1, 2]
labels = ['mAP50', 'mAP50-95', 'P', 'R']
x = range(len(labels))
width = 0.25
for i, (name, m) in enumerate(best_metrics.items()):
    values = [m['mAP50'], m['mAP50-95'], m['P'], m['R']]
    offset = (i - 1) * width
    bars = ax.bar([xi + offset for xi in x], values, width, color=colors[i], alpha=0.8)
    # 在柱上标数值
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{v:.3f}', ha='center', va='bottom', fontsize=7, rotation=0)
ax.set_xticks([xi for xi in x])
ax.set_xticklabels(labels)
ax.legend([Line2D([0],[0],color=c) for c in colors],
           [n.replace('\n',' ') for n in data], fontsize=7)
ax.set_title('最佳指标对比')
ax.set_ylim(0, 1.05)
ax.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.subplots_adjust(top=0.92)

# 保存
out_path = r'D:\Kilig\PycharmProjects\PythonProject23\model\model_comparison_v3.png'
plt.savefig(out_path, dpi=200, bbox_inches='tight')
print(f'\n对比图已保存: {out_path}')
plt.close()
