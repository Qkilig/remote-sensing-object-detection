import os, csv, yaml, glob, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

DATA = r'D:\Kilig\PycharmProjects\PythonProject23\model\model'

def get_metrics(folder):
    """Extract best metrics from a weights folder"""
    argf = os.path.join(folder, 'args.yaml')
    resf = os.path.join(folder, 'results.csv')
    if not os.path.exists(argf) or not os.path.exists(resf):
        return None
    with open(argf, encoding='utf-8') as f:
        args = yaml.safe_load(f)
    model_path = args.get('model', '')
    model_type = os.path.splitext(os.path.basename(model_path))[0]
    
    with open(resf) as f:
        rows = list(csv.DictReader(f))
    
    best_m50 = max(float(r['metrics/mAP50(B)']) for r in rows)
    best_m95 = max(float(r['metrics/mAP50-95(B)']) for r in rows)
    best_p = max(float(r['metrics/precision(B)']) for r in rows)
    best_r = max(float(r['metrics/recall(B)']) for r in rows)
    epochs = len(rows)
    
    return {
        'model_type': model_type,
        'mAP50': round(best_m50, 4),
        'mAP50-95': round(best_m95, 4),
        'P': round(best_p, 4),
        'R': round(best_r, 4),
        'epochs': epochs
    }

# Define experiment names mapping - use folder names with Chinese annotations
experiments = [
    # (folder_display_name, actual_folder_name_or_path)
    ('YOLO11n (CIoU基线)', os.path.join(DATA, 'weights1（yolo11n 未）')),
    ('YOLO11n + NWD', os.path.join(DATA, 'weights16')),
    ('YOLO11n + ADML', os.path.join(DATA, 'weights17')),
    ('YOLO11n + BiFPN', os.path.join(DATA, 'weights18')),
    ('YOLO11s', os.path.join(DATA, 'weights14（yolo11s 未）')),
    ('YOLOv8s', os.path.join(DATA, 'weights13')),
    ('YOLOv12s', os.path.join(DATA, 'weights13（yolov12s 未）')),
    ('YOLO11m (baseline)', os.path.join(DATA, 'weights1')),
    ('YOLO11m (文档改进)', os.path.join(DATA, 'weights15')),
    ('YOLOv8m', os.path.join(DATA, 'weights12')),
    ('YOLO11l (CIoU)', os.path.join(DATA, 'weights19')),
    ('YOLO11m + 全量增强', os.path.join(DATA, 'weights110')),
    ('YOLO11m + 舰船预训练', os.path.join(DATA, 'weights115')),
    ('YOLO11m + data2全量增强', os.path.join(DATA, 'weights116')),
]

# Parameter counts (known)
params_map = {
    'yolo11n': 2.6,
    'yolo11s': 11.2,
    'yolo11m': 20.1,
    'yolo11l': 25.4,
    'yolov8s': 11.2,
    'yolov8m': 25.9,
    'yolov12s': 9.7,
    'pretrained_ship': 20.1,
    None: 0,
}

# Collect data
data = []
for label, folder in experiments:
    if not os.path.exists(folder):
        print(f'WARN: {folder} not found')
        continue
    m = get_metrics(folder)
    if m is None:
        print(f'WARN: no metrics in {folder}')
        continue
    model_key = m['model_type']
    if model_key == 'last':
        # weights1（yolo11n 未） has last.pt path, it's yolo11n
        model_key = 'yolo11n'
    params = params_map.get(model_key, 0)
    data.append({
        'label': label,
        **m,
        'params': params
    })
    print(f'{label:25s} mAP50={m["mAP50"]:.4f} mAP50-95={m["mAP50-95"]:.4f} P={m["P"]:.4f} R={m["R"]:.4f} params={params}M epochs={m["epochs"]}')

# Sort by mAP50-95 descending
data.sort(key=lambda x: x['mAP50-95'], reverse=True)

# Create chart
fig, axes = plt.subplots(2, 1, figsize=(18, 11),
                         gridspec_kw={'height_ratios': [3, 1]})
fig.suptitle('YOLO系列模型遥感目标检测性能对比', fontsize=18, fontweight='bold',
             y=0.98)

labels = [d['label'] for d in data]
x = np.arange(len(labels))
bar_width = 0.18

# Colors
c_m95 = '#1565C0'
c_m50 = '#42A5F5'
c_p = '#EF6C00'
c_r = '#FFA726'

# === Top chart: grouped bars ===
ax1 = axes[0]
ax1.bar(x - 1.5*bar_width, [d['mAP50-95'] for d in data], bar_width,
        label='mAP50-95', color=c_m95, edgecolor='white', linewidth=0.5)
ax1.bar(x - 0.5*bar_width, [d['mAP50'] for d in data], bar_width,
        label='mAP50', color=c_m50, edgecolor='white', linewidth=0.5)
ax1.bar(x + 0.5*bar_width, [d['P'] for d in data], bar_width,
        label='Precision', color=c_p, edgecolor='white', linewidth=0.5)
ax1.bar(x + 1.5*bar_width, [d['R'] for d in data], bar_width,
        label='Recall', color=c_r, edgecolor='white', linewidth=0.5)

ax1.set_xticks(x)
ax1.set_xticklabels(labels, fontsize=9)
ax1.set_ylabel('Score', fontsize=12)
ax1.set_ylim(0.58, 1.02)
ax1.legend(fontsize=10, loc='lower right')
ax1.grid(True, axis='y', alpha=0.3)

# Annotate mAP50-95 values on top
for i, d in enumerate(data):
    ax1.text(i - 1.5*bar_width, d['mAP50-95'] + 0.005,
             f'{d["mAP50-95"]:.4f}', ha='center', va='bottom',
             fontsize=6.5, color=c_m95, rotation=90)
# Annotate mAP50 values
for i, d in enumerate(data):
    ax1.text(i - 0.5*bar_width, d['mAP50'] + 0.005,
             f'{d["mAP50"]:.4f}', ha='center', va='bottom',
             fontsize=6.5, color='#1565C0', rotation=90)
# Annotate Precision values
for i, d in enumerate(data):
    ax1.text(i + 0.5*bar_width, d['P'] + 0.005,
             f'{d["P"]:.4f}', ha='center', va='bottom',
             fontsize=6.5, color='#BF360C', rotation=90)
# Annotate Recall values
for i, d in enumerate(data):
    ax1.text(i + 1.5*bar_width, d['R'] + 0.005,
             f'{d["R"]:.4f}', ha='center', va='bottom',
             fontsize=6.5, color='#E65100', rotation=90)

# === Bottom chart: epochs + params ===
ax2 = axes[1]
color_epoch = '#2E7D32'
color_params = '#6A1B9A'

# Params line
ax3 = ax2.twinx()
ax3.plot(x, [d['params'] for d in data], 'o-', color=color_params,
         linewidth=2, markersize=8, label='参数量 (M)')
ax3.set_ylabel('参数量 (M)', fontsize=12, color=color_params)
ax3.tick_params(axis='y', labelcolor=color_params)
ax3.set_ylim(0, 32)

# Epochs bars
bars = ax2.bar(x, [d['epochs'] for d in data], bar_width*3, color=color_epoch,
               alpha=0.7, edgecolor='white', linewidth=0.5, label='训练轮数')
ax2.set_xticks(x)
ax2.set_xticklabels(labels, fontsize=9)
ax2.set_ylabel('训练轮数', fontsize=12, color=color_epoch)
ax2.tick_params(axis='y', labelcolor=color_epoch)
ax2.set_ylim(0, 350)
ax2.grid(True, axis='y', alpha=0.3)

# Epoch values on bars
for bar, d in zip(bars, data):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
             str(d['epochs']), ha='center', va='bottom', fontsize=8,
             color=color_epoch)

# Params values on points
for i, d in enumerate(data):
    ax3.text(i + 0.1, d['params'] + 0.5, f'{d["params"]}M',
             fontsize=8, color=color_params)

# Legend
lines1, labels1 = ax2.get_legend_handles_labels()
lines2, labels2 = ax3.get_legend_handles_labels()
ax2.legend(lines1 + lines2, labels1 + labels2, loc='upper right', fontsize=9)

plt.tight_layout(rect=[0, 0, 1, 0.95])
out = os.path.join(DATA, 'model_comparison.png')
plt.savefig(out, dpi=150, bbox_inches='tight')
plt.close()
print(f'\nSaved: {out}')
