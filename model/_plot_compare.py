import csv, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

d = r'D:\Kilig\PycharmProjects\PythonProject23\model\model'

def load_csv(p):
    with open(p) as f:
        rows = list(csv.DictReader(f))
    ep = [int(r['epoch']) for r in rows]
    m50 = [float(r['metrics/mAP50(B)']) for r in rows]
    m95 = [float(r['metrics/mAP50-95(B)']) for r in rows]
    pr = [float(r['metrics/precision(B)']) for r in rows]
    rc = [float(r['metrics/recall(B)']) for r in rows]
    box = [float(r['train/box_loss']) for r in rows]
    return ep, m50, m95, pr, rc, box

ep1, m501, m951, pr1, rc1, box1 = load_csv(os.path.join(d, 'weights1', 'results.csv'))
ep2, m502, m952, pr2, rc2, box2 = load_csv(os.path.join(d, 'weights19', 'results.csv'))

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('YOLO11m vs YOLO11l \u76f4\u63a5\u8bad\u7ec3\u6548\u679c\u5bf9\u6bd4', fontsize=16, fontweight='bold')

c1, c2 = '#2196F3', '#FF5722'
l1, l2 = 'YOLO11m (20.1M)', 'YOLO11l (25.4M)'

# 1. mAP50 & mAP50-95
ax = axes[0, 0]
ax.plot(ep1, m501, color=c1, linewidth=1.5, label=f'{l1} mAP50')
ax.plot(ep2, m502, color=c2, linewidth=1.5, label=f'{l2} mAP50')
ax.plot(ep1, m951, color=c1, linewidth=1.5, linestyle='--', label=f'{l1} mAP50-95')
ax.plot(ep2, m952, color=c2, linewidth=1.5, linestyle='--', label=f'{l2} mAP50-95')
ax.set_xlabel('Epoch')
ax.set_ylabel('mAP')
ax.set_title('mAP50 (\u2014) / mAP50-95 (- -)')
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)

best1_50 = np.argmax(m501)
best2_50 = np.argmax(m502)
best1_95 = np.argmax(m951)
best2_95 = np.argmax(m952)
ax.annotate(f'{max(m501):.4f}', (ep1[best1_50], m501[best1_50]),
            textcoords='offset points', xytext=(5, 5), fontsize=8, color=c1)
ax.annotate(f'{max(m502):.4f}', (ep2[best2_50], m502[best2_50]),
            textcoords='offset points', xytext=(5, 5), fontsize=8, color=c2)
ax.annotate(f'{max(m951):.4f}', (ep1[best1_95], m951[best1_95]),
            textcoords='offset points', xytext=(5, -12), fontsize=8, color=c1)
ax.annotate(f'{max(m952):.4f}', (ep2[best2_95], m952[best2_95]),
            textcoords='offset points', xytext=(5, -12), fontsize=8, color=c2)

# 2. Precision & Recall
ax = axes[0, 1]
ax.plot(ep1, pr1, color=c1, linewidth=1.5, label=f'{l1} P')
ax.plot(ep2, pr2, color=c2, linewidth=1.5, label=f'{l2} P')
ax.plot(ep1, rc1, color=c1, linewidth=1.5, linestyle='--', label=f'{l1} R')
ax.plot(ep2, rc2, color=c2, linewidth=1.5, linestyle='--', label=f'{l2} R')
ax.set_xlabel('Epoch')
ax.set_ylabel('Score')
ax.set_title('Precision (\u2014) / Recall (- -)')
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)

# 3. Box Loss
ax = axes[1, 0]
ax.plot(ep1, box1, color=c1, linewidth=1.5, label=l1)
ax.plot(ep2, box2, color=c2, linewidth=1.5, label=l2)
ax.set_xlabel('Epoch')
ax.set_ylabel('Loss')
ax.set_title('Box Loss (train)')
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)

# 4. Summary table
ax = axes[1, 1]
ax.axis('off')

lines = []
lines.append('Training Summary')
lines.append('=' * 28)
lines.append('')
lines.append(f'YOLO11m (20.1M params)')
lines.append(f'  \u251c Epochs: {len(ep1)}')
lines.append(f'  \u251c Best mAP50:    {max(m501):.4f}')
lines.append(f'  \u251c Best mAP50-95: {max(m951):.4f}')
lines.append(f'  \u251c Best P:        {max(pr1):.4f}')
lines.append(f'  \u2514 Best R:        {max(rc1):.4f}')
lines.append('')
lines.append(f'YOLO11l (25.4M params)')
lines.append(f'  \u251c Epochs: {len(ep2)}')
lines.append(f'  \u251c Best mAP50:    {max(m502):.4f}')
lines.append(f'  \u251c Best mAP50-95: {max(m952):.4f}')
lines.append(f'  \u251c Best P:        {max(pr2):.4f}')
lines.append(f'  \u2514 Best R:        {max(rc2):.4f}')
lines.append('')
lines.append(f'Analysis')
delta_m50 = max(m502) - max(m501)
delta_m95 = max(m952) - max(m951)
lines.append(f'  \u251c \u0394mAP50:   {delta_m50:+.4f}')
lines.append(f'  \u251c \u0394mAP50-95: {delta_m95:+.4f}')
lines.append(f'  \u2514 \u0394Params:  +{25.4-20.1:.1f}M (+{int((25.4/20.1-1)*100)}%)')

info_text = '\n'.join(lines)
ax.text(0.1, 0.95, info_text, transform=ax.transAxes, fontsize=10,
        verticalalignment='top',
        bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

plt.tight_layout()
out = os.path.join(d, 'yolo11m_vs_yolo11l.png')
plt.savefig(out, dpi=150, bbox_inches='tight')
plt.close()
print(f'Saved: {out}')
