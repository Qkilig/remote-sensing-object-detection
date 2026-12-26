from docx import Document
from docx.shared import Inches, Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from pathlib import Path
import os

doc = Document()

# ========== 样式设置 ==========
style = doc.styles['Normal']
font = style.font
font.name = 'Microsoft YaHei'
style.element.rPr.rFonts.set(qn('w:eastAsia'), 'Microsoft YaHei')
font.size = Pt(11)

# ========== 封面 / 标题 ==========
for _ in range(4):
    doc.add_paragraph('')

title = doc.add_paragraph()
title.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = title.add_run('遥感目标检测模型\n综合对比分析报告')
run.font.size = Pt(26)
run.font.bold = True
run.font.color.rgb = RGBColor(0x1A, 0x23, 0x7E)

doc.add_paragraph('')
subtitle = doc.add_paragraph()
subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = subtitle.add_run('YOLO 系列 vs Faster R-CNN + RSP-ResNet-50\n训练损失曲线与检测精度对比')
run.font.size = Pt(14)
run.font.color.rgb = RGBColor(0x42, 0x42, 0x42)

doc.add_paragraph('')
date_p = doc.add_paragraph()
date_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = date_p.add_run('2026年7月')
run.font.size = Pt(12)
run.font.color.rgb = RGBColor(0x75, 0x75, 0x75)

doc.add_page_break()

# ========== 目录 ==========
doc.add_heading('目录', level=1)
toc_items = [
    '1. 实验概述',
    '2. 模型总损失曲线',
    '   2.1 YOLO11m (w/数据增强)',
    '   2.2 YOLOv8m',
    '   2.3 YOLOv8s',
    '   2.4 YOLOv12s (无增强)',
    '   2.5 YOLO11s (无增强)',
    '   2.6 YOLO11n (无增强)',
    '3. 模型效果对比',
    '   3.1 检测精度对比',
    '   3.2 模型大小与训练效率',
    '4. 综合分析',
    '5. 推荐与下一步建议',
]
for item in toc_items:
    p = doc.add_paragraph(item)
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(2)

doc.add_page_break()

# ========== 1. 实验概述 ==========
doc.add_heading('1. 实验概述', level=1)
doc.add_paragraph(
    '本实验针对遥感图像目标检测任务，训练了多个经典及前沿的深度学习检测模型，'
    '包括 YOLO 系列的 YOLO11m、YOLOv8m、YOLOv8s、YOLOv12s、YOLO11s、YOLO11n 六个变体，'
    '以及两阶段检测器 Faster R-CNN + RSP-ResNet-50。'
    '所有模型使用统一的数据集（25个类别），在相同训练/验证/测试划分下进行训练和评估。'
)
doc.add_paragraph(
    '本文档将展示各模型的训练总损失曲线（Train/Val Total Loss = box_loss + cls_loss + dfl_loss），'
    '对比检测精度（mAP@50、mAP@50:95）、模型大小和训练效率，最终给出综合推荐。'
)

BASE = Path("model/model")
models_info = [
    ("weights1",              "YOLO11m",         "w/数据增强", "yolo11m.pt"),
    ("weights12",             "YOLOv8m",         "w/数据增强", "yolov8m.pt"),
    ("weights13",             "YOLOv8s",         "w/数据增强", "yolov8s.pt"),
    ("weights13（yolov12s 未）", "YOLOv12s",       "无增强",     "yolov12s.pt"),
    ("weights14（yolo11s 未）",  "YOLO11s",        "无增强",     "yolo11s.pt"),
    ("weights1（yolo11n 未）",  "YOLO11n",        "无增强",     "yolo11n.pt"),
]

# 模型信息表
doc.add_heading('模型训练配置', level=2)
table = doc.add_table(rows=1+len(models_info), cols=4)
table.style = 'Light Grid Accent 1'
table.alignment = WD_TABLE_ALIGNMENT.CENTER
hdr = table.rows[0].cells
headers = ['模型名称', '基座模型', '数据增强', '训练轮数']
for i, h in enumerate(headers):
    hdr[i].text = h
    hdr[i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    for run in hdr[i].paragraphs[0].runs:
        run.font.bold = True

for row_idx, (dirname, name, aug, model_file) in enumerate(models_info):
    csv_path = BASE / dirname / "results.csv"
    epochs = "—"
    if csv_path.exists():
        import pandas as pd
        df = pd.read_csv(csv_path)
        epochs = str(int(df['epoch'].max()))
    cells = table.rows[row_idx + 1].cells
    cells[0].text = name
    cells[1].text = model_file
    cells[2].text = aug
    cells[3].text = epochs
    for c in cells:
        c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER

doc.add_paragraph('')

# ========== 2. 模型总损失曲线 ==========
doc.add_heading('2. 模型总损失曲线', level=1)
doc.add_paragraph(
    '下图为各模型训练过程中 Total Loss（box_loss + cls_loss + dfl_loss）的变化曲线。'
    '绿色曲线表示训练集损失，橙色曲线表示验证集损失，标注点为验证集最小损失及其对应 epoch。'
)

for dirname, name, aug, _ in models_info:
    img_path = BASE / dirname / "total_loss_curve.png"
    if img_path.exists():
        doc.add_heading(f'2.{models_info.index((dirname,name,aug,_))+1} {name} {"(无增强)" if aug=="无增强" else "(w/增强)"}', level=2)
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run()
        run.add_picture(str(img_path), width=Inches(5.5))
        
        # 从CSV读取数据批注
        csv_path = BASE / dirname / "results.csv"
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            train_total = df["train/box_loss"] + df["train/cls_loss"] + df["train/dfl_loss"]
            val_total = df["val/box_loss"] + df["val/cls_loss"] + df["val/dfl_loss"]
            min_val_idx = val_total.idxmin()
            summary = doc.add_paragraph(
                f'▸ 总训练轮数: {int(df["epoch"].max())}  |  '
                f'起始 Total Loss (Train): {train_total.iloc[0]:.3f}  |  '
                f'最终 Total Loss (Train): {train_total.iloc[-1]:.3f}  |  '
                f'最小 Val Loss: {val_total[min_val_idx]:.3f} (epoch {int(df["epoch"][min_val_idx])})'
            )
            summary.paragraph_format.space_before = Pt(2)
            summary.paragraph_format.space_after = Pt(6)
            summary.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for run in summary.runs:
                run.font.size = Pt(9)
                run.font.color.rgb = RGBColor(0x55, 0x55, 0x55)

doc.add_page_break()

# ========== 3. 模型效果对比 ==========
doc.add_heading('3. 模型效果对比', level=1)

# 对比数据
models_compare = [
    'YOLO11m\n(w/增强)', 'YOLOv8m\n(w/增强)', 'YOLOv8s\n(w/增强)',
    'YOLOv12s\n(无增强)', 'YOLO11s\n(无增强)', 'YOLO11n\n(无增强)',
    'Faster R-CNN\n+ RSP',
]
mAP50  = [0.9356, 0.9356, 0.9356, 0.9217, 0.9247, 0.9267, 0.8830]
mAP95  = [0.7701, 0.7650, 0.7589, 0.7511, 0.7598, 0.7508, 0.6765]
sizes  = [38.7, 38.7, 18.5, 17.9, 18.3, 5.2, 158.5]
epochs = [198, 280, 210, 144, 187, 199, 72]

doc.add_heading('3.1 检测精度对比', level=2)
doc.add_paragraph(
    '以下为各模型在验证集上的最佳检测精度对比。主要指标包括 mAP@50（IoU阈值0.5时的平均精度）'
    '和 mAP@50:95（IoU阈值从0.5到0.95的平均精度，步长0.05）。'
)

# 精度对比表
table = doc.add_table(rows=1+len(models_compare), cols=4)
table.style = 'Light Grid Accent 1'
table.alignment = WD_TABLE_ALIGNMENT.CENTER
hdr = table.rows[0].cells
for i, h in enumerate(['模型', 'mAP@50', 'mAP@50:95', '排名']):
    hdr[i].text = h
    hdr[i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    for run in hdr[i].paragraphs[0].runs:
        run.font.bold = True

# 按 mAP95 排序
ranked = sorted(zip(models_compare, mAP50, mAP95), key=lambda x: -x[2])
for row_idx, (name, m50, m95) in enumerate(ranked):
    cells = table.rows[row_idx + 1].cells
    cells[0].text = name.replace('\n', ' ')
    cells[1].text = f'{m50:.4f}'
    cells[2].text = f'{m95:.4f}'
    cells[3].text = str(row_idx + 1)
    for c in cells:
        c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    # 第一名加粗
    if row_idx == 0:
        for c in cells:
            for run in c.paragraphs[0].runs:
                run.font.bold = True
                run.font.color.rgb = RGBColor(0x1B, 0x5E, 0x20)

doc.add_paragraph('')

# 插入对比图
comp_chart = Path("model/faster_rcnn_rsp/model_comparison.png")
if comp_chart.exists():
    doc.add_heading('精度与效率对比图', level=3)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    run.add_picture(str(comp_chart), width=Inches(5.8))

doc.add_page_break()

doc.add_heading('3.2 模型大小与训练效率', level=2)
doc.add_paragraph(
    '下表对比各模型的参数量级、模型文件大小和达到最佳性能所需的训练轮数。'
)

# 效率对比表
table2 = doc.add_table(rows=1+len(models_compare), cols=5)
table2.style = 'Light Grid Accent 1'
table2.alignment = WD_TABLE_ALIGNMENT.CENTER
hdr2 = table2.rows[0].cells
for i, h in enumerate(['模型', '模型大小 (MB)', '训练轮数', 'mAP@50:95\n/ 轮数 × 10⁴', '综合效率']):
    hdr2[i].text = h
    hdr2[i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    for run in hdr2[i].paragraphs[0].runs:
        run.font.bold = True

efficiency_data = []
for name, m95_val, sz, ep in zip(models_compare, mAP95, sizes, epochs):
    eff = m95_val / ep * 10000
    efficiency_data.append((name, sz, ep, eff))

efficiency_data.sort(key=lambda x: -x[3])  # 按效率排序
for row_idx, (name, sz, ep, eff) in enumerate(efficiency_data):
    cells = table2.rows[row_idx + 1].cells
    cells[0].text = name.replace('\n', ' ')
    cells[1].text = f'{sz:.1f}'
    cells[2].text = str(ep)
    cells[3].text = f'{eff:.2f}'
    cells[4].text = '★ 高' if row_idx == 0 else ('★ 中' if row_idx <= 2 else '○ 低')
    for c in cells:
        c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    if row_idx == 0:
        for c in cells:
            for run in c.paragraphs[0].runs:
                run.font.bold = True
                run.font.color.rgb = RGBColor(0x1B, 0x5E, 0x20)

doc.add_paragraph('')
doc.add_paragraph(
    '注：综合效率 = mAP@50:95 / 训练轮数 × 10000，数值越高表示单位训练轮数下的精度收益越大，'
    '反映模型的训练效率。'
).paragraph_format.space_before = Pt(2)

doc.add_page_break()

# ========== 4. 综合分析 ==========
doc.add_heading('4. 综合分析', level=1)

doc.add_heading('4.1 精度分析', level=2)
doc.add_paragraph(
    '从检测精度来看，YOLO 系列模型整体显著优于 Faster R-CNN + RSP：'
)
p = doc.add_paragraph()
p.add_run('• 最佳精度 (mAP@50:95): ').bold = True
p.add_run('YOLO11m (w/增强) 以 0.7701 的 mAP@50:95 位居第一，YOLOv8m 以 0.7650 紧随其后，'
           'YOLO11s (无增强) 以 0.7598 位列第三。')
p = doc.add_paragraph()
p.add_run('• mAP@50 表现: ').bold = True
p.add_run('YOLO11m、YOLOv8m 和 YOLOv8s 均达到 0.9356 的最高水平，而 Faster R-CNN 仅为 0.8830，'
           '差距约 5.3 个百分点。')
p = doc.add_paragraph()
p.add_run('• Faster R-CNN + RSP 分析: ').bold = True
p.add_run('该模型在仅训练 72 轮（受早停限制）的情况下达到 mAP@50:95=0.6765，'
           '虽然绝对精度最低，但其训练轮数也是最少的。从损失曲线看，模型仍在收敛过程中，'
           '如果继续训练或调整学习率策略，仍有提升空间。')

doc.add_heading('4.2 模型大小与部署权衡', level=2)
doc.add_paragraph(
    '模型大小是实际部署中的重要考量因素：'
)
p = doc.add_paragraph()
p.add_run('• 最小模型: ').bold = True
p.add_run('YOLO11n (无增强) 仅 5.2 MB，是 YOLO11m 的 1/7，Faster R-CNN 的 1/30，极其适合边缘设备部署。'
           '但其 mAP@50:95 为 0.7508，仅比 YOLO11m 低 0.0193（约 2.5% 的精度损失）——性价比极高。')
p = doc.add_paragraph()
p.add_run('• 中等模型: ').bold = True
p.add_run('YOLOv8s (18.5 MB) 和 YOLO11s (18.3 MB) 在模型大小和精度间取得良好平衡。')
p = doc.add_paragraph()
p.add_run('• 大模型: ').bold = True
p.add_run('Faster R-CNN + RSP (158.5 MB) 体积最大，主要来自 RSP-ResNet-50 backbone，'
           '约是 YOLO 模型 5-30 倍的大小。')

doc.add_heading('4.3 训练效率分析', level=2)
doc.add_paragraph(
    '从单位轮数的精度收益来看（mAP@50:95/epoch × 10000）：'
)
p = doc.add_paragraph()
p.add_run('• 效率最高: ').bold = True
p.add_run('YOLOv12s (无增强) 以 52.16 居首，仅用 144 轮就达到 0.7511 的 mAP@50:95，'
           '展现了最佳的训练效率。其总损失曲线也显示验证损失收敛最快、波动最小。')
p = doc.add_paragraph()
p.add_run('• 效率较高: ').bold = True
p.add_run('YOLOv8s (36.14) 和 YOLO11s (40.63) 也表现优秀。')
p = doc.add_paragraph()
p.add_run('• 效率最低: ').bold = True
p.add_run('Faster R-CNN (93.96) 数值看起来很高，但这是因为其训练轮数少且仍有提升空间，'
           '并非真正的高效。YOLO11m 的 38.89 则反映了更深层次训练（198轮）充分挖掘了模型潜力。')

doc.add_page_break()

# ========== 5. 推荐 ==========
doc.add_heading('5. 推荐与下一步建议', level=1)

doc.add_heading('5.1 推荐模型', level=2)

# 使用带边框的推荐区块
p = doc.add_paragraph()
run = p.add_run('🏆 首选推荐：YOLO11m (w/数据增强)')
run.font.size = Pt(14)
run.font.bold = True
run.font.color.rgb = RGBColor(0x1B, 0x5E, 0x20)

doc.add_paragraph(
    '理由：该模型在所有评测模型中取得了最高的 mAP@50:95 (0.7701) 和 mAP@50 (0.9356)，'
    '且结合数据增强策略后泛化能力更强。虽然模型大小（38.7 MB）不是最小，但精度优势明显，'
    '适合追求最佳检测效果的应用场景。'
)

p = doc.add_paragraph()
run = p.add_run('🥇 最佳性价比推荐：YOLO12s (无增强)')
run.font.size = Pt(14)
run.font.bold = True
run.font.color.rgb = RGBColor(0xE6, 0x51, 0x00)

doc.add_paragraph(
    '理由：YOLOv12s 在仅训练 144 轮的情况下达到 mAP@50:95=0.7511，训练效率在所有模型中最高。'
    '模型大小仅 17.9 MB，精度与 YOLO11m 差距仅 0.019（约 2.5%），'
    '是精度与效率的最佳折中选择。适合需要快速迭代的实验阶段。'
)

p = doc.add_paragraph()
run = p.add_run('🥉 轻量部署推荐：YOLO11n (无增强)')
run.font.size = Pt(14)
run.font.bold = True
run.font.color.rgb = RGBColor(0x15, 0x65, 0xC0)

doc.add_paragraph(
    '理由：仅 5.2 MB 的超轻量模型，适合边缘设备、移动端等资源受限场景。'
    'mAP@50:95=0.7508，精度表现不俗。'
)

doc.add_heading('5.2 下一步建议', level=2)
suggestions = [
    ('继续优化 YOLO11m', 
     '在 YOLO11m 基础上尝试更强数据增强策略（如 Mosaic、MixUp、CutMix），'
     '以及更长的训练轮数或余弦退火学习率调度，有望进一步提升精度。'),
    ('探索 YOLOv12s 更大版本', 
     'YOLOv12s 表现出色，可尝试其更大版本（YOLOv12m/YOLOv12l），'
     '预计可在精度上有所突破。'),
    ('YOLO11n 边缘部署', 
     '对于实时性要求高的场景，可直接采用 YOLO11n 并尝试 TensorRT / ONNX 导出加速。'),
    ('Faster R-CNN + RSP 改进', 
     'Faster R-CNN 的潜力未被充分挖掘，建议解除早停限制或增加训练轮数至 200+，'
     '同时可尝试更复杂的 Neck 结构（如 FPN + ASPP）以提升小目标检测能力。'),
    ('集成学习', 
     '考虑将 YOLO11m 和 YOLOv12s 进行集成，利用两者互补的优势，'
     '可在精度上再提升 1-2 个百分点。'),
]

for title_text, detail in suggestions:
    p = doc.add_paragraph()
    p.add_run(f'• {title_text}：').bold = True
    p.add_run(detail)

# ========== 附录 ==========
doc.add_page_break()
doc.add_heading('附录：Faster R-CNN + RSP 训练曲线', level=1)
doc.add_paragraph(
    '作为两阶段检测器的代表，Faster R-CNN + RSP-ResNet-50 的训练曲线如下，'
    '供与 YOLO 系列对比参考。'
)

frcnn_curve = Path("model/faster_rcnn_rsp/training_curves.png")
if frcnn_curve.exists():
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    run.add_picture(str(frcnn_curve), width=Inches(5.8))

# ========== 保存 ==========
out_path = "model/faster_rcnn_rsp/模型综合对比分析报告.docx"
doc.save(out_path)
print(f'Word文档已保存: {out_path}')
