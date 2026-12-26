"""
预测结果可视化分析
生成 model/predict_results/analysis.png
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os
import cv2
import numpy as np
from collections import Counter
from pathlib import Path

# ── 路径 ──
CROP_DIR = Path(r"D:\Kilig\PycharmProjects\PythonProject23\model\predict_results\crops")
IMG_DIR  = Path(r"D:\Kilig\PycharmProjects\PythonProject23\model\predict_results\images")
OUTPUT   = Path(r"D:\Kilig\PycharmProjects\PythonProject23\model\predict_results\analysis.png")

# 类别名称
CLASS_NAMES = [
    "HM", "LQS", "QHS", "MS",
    "A1_SU-35", "A2_C-130", "A3_C-17", "A4_C-5", "A5_F-16",
    "A6_TU-160", "A7_E-3", "A8_B-52", "A9_P-3C", "A10_B-1B",
    "A11_E-8", "A12_TU-22", "A13_F-15", "A14_KC-135", "A15_F-22",
    "A16_FA-18", "A17_TU-95", "A18_KC-10", "A19_SU-34", "A20_SU-24",
    "FSC"
]

# ── 1. 统计各类检测数 ──
cls_counts = Counter()
for f in os.listdir(CROP_DIR):
    parts = f.split('_')
    try:
        cls_id = int(parts[-3])
        cls_counts[cls_id] += 1
    except (ValueError, IndexError):
        pass

# ── 2. 统计有/无目标图片数 ──
total_imgs = len([f for f in os.listdir(IMG_DIR) if f.endswith('.jpg') or f.endswith('.bmp')])
# 统计原图中有标注的文件数（从原数据集的 labels 目录看哪些已有标注）
DATA_LABEL_DIR = Path(r"D:\BaiduNetdiskDownload\labelimg_all_modified\labels")
labeled_files = set()
for f in os.listdir(DATA_LABEL_DIR):
    if f.endswith('.txt') and f != 'classes.txt':
        labeled_files.add(os.path.splitext(f)[0] + '.bmp')

# ── 3. 计算各类置信度均值 ──
conf_by_class = {cid: [] for cid in range(25)}
for f in os.listdir(CROP_DIR):
    parts = f.split('_')
    try:
        cls_id = int(parts[-3])
        conf_str = parts[-1].replace('.jpg', '')
        conf = float(conf_str)
        conf_by_class[cls_id].append(conf)
    except (ValueError, IndexError):
        pass

# ── 绘图 ──
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

fig = plt.figure(figsize=(18, 10))
gs = fig.add_gridspec(2, 3, hspace=0.35, wspace=0.3)

# ── (A) 柱状图：4类舰船 ──
ax1 = fig.add_subplot(gs[0, 0])
ship_ids = [0, 1, 2, 3]
ship_counts = [cls_counts.get(i, 0) for i in ship_ids]
ship_names = [CLASS_NAMES[i] for i in ship_ids]
colors_ship = ['#4C72B0', '#55A868', '#C44E52', '#8172B2']

bars = ax1.bar(ship_names, ship_counts, color=colors_ship, width=0.5, edgecolor='white')
for bar, count in zip(bars, ship_counts):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 40,
             str(count), ha='center', va='bottom', fontsize=13, fontweight='bold')

ax1.set_title("舰船类（正确检测）", fontsize=14, fontweight='bold', pad=10)
ax1.set_ylabel("检测数量", fontsize=12)
ax1.set_ylim(0, max(ship_counts) * 1.2)
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)

# ── (B) 柱状图：非舰船误检 ──
ax2 = fig.add_subplot(gs[0, 1])
fp_ids = [i for i in range(4, 25) if cls_counts.get(i, 0) > 0]
fp_counts = [cls_counts.get(i, 0) for i in fp_ids]
fp_names = [CLASS_NAMES[i] for i in fp_ids]

if fp_ids:
    colors_fp = plt.cm.Reds(np.linspace(0.3, 0.8, len(fp_ids)))
    bars2 = ax2.barh(fp_names[::-1], fp_counts[::-1], color=colors_fp[::-1], height=0.6, edgecolor='white')
    for bar, count in zip(bars2, fp_counts[::-1]):
        ax2.text(bar.get_width() + 5, bar.get_y() + bar.get_height()/2,
                 str(count), ha='left', va='center', fontsize=11, fontweight='bold')
    ax2.set_title(f"误检（{sum(fp_counts)} 个，占 {sum(fp_counts)/max(sum(cls_counts.values()),1)*100:.1f}%）",
                  fontsize=14, fontweight='bold', pad=10, color='#C44E52')
else:
    ax2.text(0.5, 0.5, "无误检", ha='center', va='center', fontsize=14, transform=ax2.transAxes)

ax2.set_xlabel("检测数量", fontsize=12)
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)

# ── (C) 饼图 ──
ax3 = fig.add_subplot(gs[0, 2])
ship_total = sum(ship_counts)
fp_total = sum(fp_counts)
labels_pie = [f"舰船 4 类\n{ship_total} ({ship_total/max(total_imgs,1):.2f}/图)",
              f"误检 {len(fp_ids)} 类\n{fp_total} ({fp_total/max(total_imgs,1):.2f}/图)"]
sizes_pie = [ship_total, fp_total]
colors_pie = ['#4C72B0', '#C44E52']
explode = (0, 0.05)

wedges, texts, autotexts = ax3.pie(sizes_pie, explode=explode, labels=labels_pie,
                                    colors=colors_pie, autopct='%1.1f%%',
                                    startangle=90, textprops={'fontsize': 12})
for t in autotexts:
    t.set_fontweight('bold')
    t.set_fontsize(13)
ax3.set_title("检测构成", fontsize=14, fontweight='bold', pad=10)

# ── (D) 置信度分布箱线图 ──
ax4 = fig.add_subplot(gs[1, 0])
ship_conf_data = [conf_by_class[i] for i in ship_ids if conf_by_class[i]]
bp = ax4.boxplot(ship_conf_data, labels=ship_names, patch_artist=True,
                 widths=0.5, showmeans=True, meanprops=dict(marker='D', markerfacecolor='white', markersize=6))
for patch, color in zip(bp['boxes'], colors_ship):
    patch.set_facecolor(color)
    patch.set_alpha(0.6)
ax4.set_title("舰船类检测置信度分布", fontsize=14, fontweight='bold', pad=10)
ax4.set_ylabel("置信度", fontsize=12)
ax4.set_ylim(0, 1.05)
ax4.spines['top'].set_visible(False)
ax4.spines['right'].set_visible(False)

# ── (E) 图片有目标率 + 检测密度 ──
ax5 = fig.add_subplot(gs[1, 1])
# 计算每张图的目标数
objs_per_img = Counter()
for f in os.listdir(CROP_DIR):
    parts = f.split('_')
    try:
        img_name = '_'.join(parts[:-3])  # 原始图片名
        objs_per_img[img_name] += 1
    except:
        pass

img_counts = list(objs_per_img.values())
ax5.hist(img_counts, bins=30, color='#4C72B0', edgecolor='white', alpha=0.8)
ax5.axvline(x=np.mean(img_counts), color='#C44E52', linestyle='--', linewidth=2,
            label=f'均值: {np.mean(img_counts):.2f}')
ax5.axvline(x=np.median(img_counts), color='#55A868', linestyle=':', linewidth=2,
            label=f'中位数: {np.median(img_counts):.0f}')
ax5.set_xlabel("单图目标数", fontsize=12)
ax5.set_ylabel("图片数", fontsize=12)
ax5.set_title("检测密度分布", fontsize=14, fontweight='bold', pad=10)
ax5.legend(fontsize=11)
ax5.spines['top'].set_visible(False)
ax5.spines['right'].set_visible(False)

# ── (F) 汇总文本 ──
ax6 = fig.add_subplot(gs[1, 2])
ax6.axis('off')

# 样本图
sample_img_dir = IMG_DIR
samples_to_show = ['HM_000001.jpg', 'LQS_000001.jpg', 'QHS_000001.jpg', 'MS_000001.jpg']
found_samples = []
for s in samples_to_show:
    p = sample_img_dir / s
    if p.exists():
        found_samples.append(str(p))
    if len(found_samples) >= 4:
        break

# 如果找不到直接用第1-4张
if len(found_samples) < 4:
    all_imgs = sorted([f for f in os.listdir(sample_img_dir) if f.endswith('.jpg')])
    for f in all_imgs:
        p = sample_img_dir / f
        if str(p) not in found_samples:
            found_samples.append(str(p))
        if len(found_samples) >= 4:
            break

for i, path in enumerate(found_samples):
    img = cv2.imread(path)
    if img is None:
        continue
    h, w = img.shape[:2]
    # 缩放到小尺寸
    max_dim = 150
    if w > h:
        new_w = max_dim
        new_h = int(h * max_dim / w)
    else:
        new_h = max_dim
        new_w = int(w * max_dim / h)
    img_small = cv2.resize(img, (new_w, new_h))
    # 转 RGB
    img_rgb = cv2.cvtColor(img_small, cv2.COLOR_BGR2RGB)
    # 计算插入位置
    row = i // 2
    col = i % 2
    left = 0.05 + col * 0.48
    bottom = 0.55 - row * 0.45
    ax6.imshow(img_rgb, extent=[left, left + 0.42, bottom, bottom + 0.38], aspect='auto')
    cls_name = os.path.basename(path).split('_')[0]
    ax6.text(left + 0.21, bottom - 0.03, cls_name,
             ha='center', va='top', fontsize=10, fontweight='bold',
             transform=ax6.transData)

# 汇总文字
stats_text = (
    f"检测汇总\n"
    f"{'─'*25}\n"
    f"总图片数:   {total_imgs}\n"
    f"总检测数:   {sum(cls_counts.values())}\n"
    f"平均每图:   {sum(cls_counts.values())/max(total_imgs,1):.2f}\n"
    f"正确检测:   {ship_total} ({ship_total/max(total_imgs,1):.2f}/图)\n"
    f"误检:       {fp_total} ({fp_total/max(total_imgs,1):.2f}/图)\n"
    f"准确率:     {ship_total/max(sum(cls_counts.values()),1)*100:.1f}%\n"
    f"\n数据来源: weights110 (YOLO11m)\n"
    f"置信度阈值: 0.25"
)
ax6.text(0.65, 0.35, stats_text, transform=ax6.transAxes,
         fontsize=11, verticalalignment='top',
         bbox=dict(boxstyle='round', facecolor='#f0f0f0', alpha=0.8))

fig.suptitle("模型泛化性测试 — YOLO11m (weights110) 在新数据集上的检测分析",
             fontsize=16, fontweight='bold', y=0.98)

fig.savefig(OUTPUT, dpi=150, bbox_inches='tight', pad_inches=0.3)
print(f"分析图已保存: {OUTPUT}")
print(f"总检测: {sum(cls_counts.values())}, 舰船: {ship_total}, 误检: {fp_total}")
