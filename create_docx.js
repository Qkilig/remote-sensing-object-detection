const fs = require("fs");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell,
  Header, Footer, AlignmentType, LevelFormat, PageNumber,
  HeadingLevel, BorderStyle, WidthType, ShadingType, PageBreak
} = require("docx");

// ===== 颜色常量 =====
const BLUE = "2E75B6";
const DARK = "1F3864";
const GRAY = "F2F2F2";

// ===== 工具函数 =====
function heading1(text) {
  return new Paragraph({
    spacing: { before: 360, after: 200 },
    heading: HeadingLevel.HEADING_1,
    children: [new TextRun({ text, bold: true, font: "SimHei", size: 32, color: DARK })],
  });
}

function heading2(text) {
  return new Paragraph({
    spacing: { before: 280, after: 160 },
    heading: HeadingLevel.HEADING_2,
    children: [new TextRun({ text, bold: true, font: "SimHei", size: 28, color: BLUE })],
  });
}

function para(text, opts = {}) {
  const runs = [];
  if (typeof text === "string") {
    runs.push(new TextRun({ text, font: "SimSun", size: 24, ...opts }));
  } else {
    text.forEach(t => runs.push(new TextRun({ font: "SimSun", size: 24, ...t })));
  }
  return new Paragraph({
    spacing: { after: 120, line: 360 },
    indent: opts.noIndent ? undefined : { firstLine: 480 },
    children: runs,
  });
}

function bullet(text) {
  const runs = [];
  if (typeof text === "string") {
    runs.push(new TextRun({ text, font: "SimSun", size: 24 }));
  } else {
    text.forEach(t => runs.push(new TextRun({ font: "SimSun", size: 24, ...t })));
  }
  return new Paragraph({
    spacing: { after: 80, line: 360 },
    numbering: { reference: "bullets", level: 0 },
    children: runs,
  });
}

function emptyLine() {
  return new Paragraph({ spacing: { after: 60 }, children: [] });
}

// ===== 制表函数 =====
const border = { style: BorderStyle.SINGLE, size: 1, color: "999999" };
const borders = { top: border, bottom: border, left: border, right: border };
const cellMargins = { top: 60, bottom: 60, left: 100, right: 100 };

function cell(text, opts = {}) {
  const runs = [];
  if (typeof text === "string") {
    runs.push(new TextRun({ text, font: "SimSun", size: 20, bold: !!opts.bold, color: opts.color || "000000" }));
  } else {
    text.forEach(t => runs.push(new TextRun({ font: "SimSun", size: 20, bold: !!t.bold, color: t.color || "000000", ...t })));
  }
  return new TableCell({
    borders,
    width: { size: opts.width || 2000, type: WidthType.DXA },
    shading: opts.shading ? { fill: opts.shading, type: ShadingType.CLEAR } : undefined,
    margins: cellMargins,
    verticalAlign: "center",
    children: [new Paragraph({
      spacing: { after: 40, line: 280 },
      alignment: opts.align || AlignmentType.LEFT,
      children: runs,
    })],
  });
}

// ===== 文档内容 =====
const children = [];

// 标题
children.push(new Paragraph({
  spacing: { before: 600, after: 200 },
  alignment: AlignmentType.CENTER,
  children: [new TextRun({ text: "Faster R-CNN + RSP 遥感预训练检测模型", bold: true, font: "SimHei", size: 40, color: DARK })],
}));
children.push(new Paragraph({
  spacing: { after: 100 },
  alignment: AlignmentType.CENTER,
  children: [new TextRun({ text: "技术说明文档", bold: true, font: "SimHei", size: 36, color: DARK })],
}));
children.push(emptyLine());
children.push(new Paragraph({
  spacing: { after: 60 },
  alignment: AlignmentType.CENTER,
  children: [new TextRun({ text: "2026年7月", font: "SimSun", size: 24, color: "666666" })],
}));
children.push(new Paragraph({ children: [new PageBreak()] }));

// ===== 一、Faster R-CNN 概述 =====
children.push(heading1("一、Faster R-CNN 概述"));
children.push(para("Faster R-CNN（Faster Region-based Convolutional Neural Network）是目标检测领域的经典两阶段（Two-Stage）检测框架，由任少卿等人于2015年提出。该模型在Fast R-CNN的基础上引入了区域提议网络（Region Proposal Network，RPN），实现了端到端的训练，大幅提升了检测速度和精度。"));
children.push(para("Faster R-CNN的核心架构包含以下关键组件："));
children.push(emptyLine());

children.push(heading2("1.1 骨干网络（Backbone）"));
children.push(para("骨干网络负责从输入图像中提取多层次的特征图。本项目中采用ResNet-50作为骨干网络，并配合特征金字塔网络（Feature Pyramid Network，FPN）增强多尺度特征表达能力。FPN通过自顶向下的路径和横向连接，将深层语义信息与浅层细节信息融合，显著提升了对小目标的检测能力。"));

children.push(heading2("1.2 区域提议网络（RPN）"));
children.push(para("RPN是一个轻量级的全卷积网络，在特征图上滑动扫描，为每个位置生成一系列锚框（Anchor Boxes），并通过二分类（前景/背景）和边界框回归，筛选出可能包含目标的候选区域。RPN的引入使得候选区域生成几乎零成本，彻底解决了之前Selective Search等方法的速度瓶颈。"));

children.push(heading2("1.3 RoI Pooling 与预测头"));
children.push(para("RoI Pooling层将RPN输出的不同尺寸候选区域映射为固定大小的特征图，然后送入后续的全连接层进行分类（判断目标类别）和边界框回归（精调目标位置）。Faster R-CNN采用多任务损失函数联合训练分类和回归分支。"));

// ===== 二、RSP 遥感预训练 =====
children.push(heading1("二、RSP（Remote Sensing Pretraining）遥感预训练"));
children.push(para("RSP（Remote Sensing Pretraining）是一种针对遥感图像的专用预训练方法，由中国科学院相关团队提出。不同于在ImageNet自然图像上预训练的常规做法，RSP直接在遥感图像数据上进行预训练，使模型能够更好地适应遥感图像的特殊分布和特征模式。"));
children.push(para("RSP-ResNet-50的核心技术指标如下："));
children.push(emptyLine());

// 表格1
const colW1 = [2400, 6600];
children.push(new Table({
  width: { size: 9000, type: WidthType.DXA },
  columnWidths: colW1,
  rows: [
    new TableRow({ children: [
      cell("项目", { width: colW1[0], bold: true, shading: BLUE, color: "FFFFFF" }),
      cell("说明", { width: colW1[1], bold: true, shading: BLUE, color: "FFFFFF" }),
    ]}),
    new TableRow({ children: [
      cell("预训练数据集", { width: colW1[0], shading: GRAY }),
      cell("MillionAID（百万级遥感图像数据集，51类场景分类）", { width: colW1[1] }),
    ]}),
    new TableRow({ children: [
      cell("预训练轮数", { width: colW1[0], shading: GRAY }),
      cell("300轮（Epoch 300）", { width: colW1[1] }),
    ]}),
    new TableRow({ children: [
      cell("Top-1 准确率", { width: colW1[0], shading: GRAY }),
      cell("98.99%（MillionAID验证集）", { width: colW1[1] }),
    ]}),
    new TableRow({ children: [
      cell("骨干网络", { width: colW1[0], shading: GRAY }),
      cell("ResNet-50（约25.6M参数）", { width: colW1[1] }),
    ]}),
    new TableRow({ children: [
      cell("权重文件大小", { width: colW1[0], shading: GRAY }),
      cell("约284MB（含优化器状态）", { width: colW1[1] }),
    ]}),
  ],
}));
children.push(emptyLine());
children.push(para("由于遥感图像具有多尺度、多方向、多时相的特点，且目标通常尺度变化大、背景复杂，在ImageNet上预训练的模型往往无法充分捕捉遥感图像特有的视觉模式。RSP通过在MillionAID等大规模遥感数据集上预训练，为下游遥感检测任务提供了更优的初始化权重。"));

// ===== 三、结合方式 =====
children.push(heading1("三、Faster R-CNN + RSP 的结合方式"));
children.push(para("将RSP预训练权重加载到torchvision实现的Faster R-CNN模型中，其技术路线如下："));
children.push(emptyLine());
children.push(bullet([{ text: "模型框架：", bold: true }, { text: "使用 torchvision 库中的 fasterrcnn_resnet50_fpn() 函数构建基础模型，该模型默认采用在COCO数据集上预训练的权重。" }]));
children.push(bullet([{ text: "RSP权重加载：", bold: true }, { text: "将下载的RSP-ResNet-50-E300检查点（checkpoint）中的model状态字典，通过 load_state_dict() 方法加载到模型的 backbone.body（即ResNet-50）部分。RSP权重的键名与torchvision ResNet-50完全对齐（如 conv1.weight、layer1.0.conv1.weight 等），无需额外映射。" }]));
children.push(bullet([{ text: "权重替换验证：", bold: true }, { text: "加载后 missing=0（全部加载成功），unexpected=2（仅fc.weight和fc.bias未被使用，属于分类头部分，属于正常丢弃）" }]));
children.push(bullet([{ text: "分类头替换：", bold: true }, { text: "将原模型RoI头的分类预测器（原为COCO 91类）替换为 FastRCNNPredictor，输出维度设为本项目的25类（含背景），完成检测头的适配。" }]));
children.push(emptyLine());
children.push(para("这种结合方式的优势在于：既保留了RSP在遥感场景分类上学到的通用视觉表征，又通过Faster R-CNN的两阶段检测架构实现了精确的目标定位能力。RSP权重提供了比ImageNet预训练更适用于遥感图像的底层特征初始化，理论上能够加速收敛并提升最终精度。"));

// ===== 四、实验配置 =====
children.push(heading1("四、本项目实验配置"));
children.push(heading2("4.1 数据集"));
children.push(para("本实验采用自建的遥感目标检测数据集，共包含4481张图像，按以下比例划分："));
children.push(emptyLine());
const colW2 = [3000, 2000, 2000, 2000];
children.push(new Table({
  width: { size: 9000, type: WidthType.DXA },
  columnWidths: colW2,
  rows: [
    new TableRow({ children: [
      cell("数据集", { width: colW2[0], bold: true, shading: BLUE, color: "FFFFFF" }),
      cell("图像数", { width: colW2[1], bold: true, shading: BLUE, color: "FFFFFF", align: AlignmentType.CENTER }),
      cell("标注数", { width: colW2[2], bold: true, shading: BLUE, color: "FFFFFF", align: AlignmentType.CENTER }),
      cell("占比", { width: colW2[3], bold: true, shading: BLUE, color: "FFFFFF", align: AlignmentType.CENTER }),
    ]}),
    new TableRow({ children: [
      cell("训练集（Train）", { width: colW2[0], shading: GRAY }),
      cell("3,136", { width: colW2[1], align: AlignmentType.CENTER, shading: GRAY }),
      cell("14,636", { width: colW2[2], align: AlignmentType.CENTER, shading: GRAY }),
      cell("70%", { width: colW2[3], align: AlignmentType.CENTER, shading: GRAY }),
    ]}),
    new TableRow({ children: [
      cell("验证集（Validation）", { width: colW2[0] }),
      cell("896", { width: colW2[1], align: AlignmentType.CENTER }),
      cell("4,249", { width: colW2[2], align: AlignmentType.CENTER }),
      cell("20%", { width: colW2[3], align: AlignmentType.CENTER }),
    ]}),
    new TableRow({ children: [
      cell("测试集（Test）", { width: colW2[0], shading: GRAY }),
      cell("449", { width: colW2[1], align: AlignmentType.CENTER, shading: GRAY }),
      cell("2,048", { width: colW2[2], align: AlignmentType.CENTER, shading: GRAY }),
      cell("10%", { width: colW2[3], align: AlignmentType.CENTER, shading: GRAY }),
    ]}),
  ],
}));
children.push(emptyLine());
children.push(para([{ text: "数据集包含共25类目标", bold: true }, { text: "，分为三大类：4种舰船类型（HM、LQS、QHS、MS）、20种飞机类型（A1_SU-35至A20_SU-24）和1种车辆类型（FSC）。" }]));

children.push(heading2("4.2 训练超参数"));
children.push(emptyLine());
const colW3 = [3000, 6000];
children.push(new Table({
  width: { size: 9000, type: WidthType.DXA },
  columnWidths: colW3,
  rows: [
    ["参数名", "值"].map((v, i) => cell(v, { width: colW3[i], bold: true, shading: BLUE, color: "FFFFFF" })),
    ["骨干网络", "ResNet-50 + FPN"].map((v, i) => cell(v, { width: colW3[i], shading: i === 0 ? GRAY : undefined })),
    ["预训练权重", "RSP-ResNet-50-E300（遥感预训练）"].map((v, i) => cell(v, { width: colW3[i] })),
    ["Batch Size", "2（受限于8GB显存）"].map((v, i) => cell(v, { width: colW3[i], shading: i === 0 ? GRAY : undefined })),
    ["初始学习率", "0.005"].map((v, i) => cell(v, { width: colW3[i] })),
    ["优化器", "SGD（momentum=0.9, weight_decay=0.0005）"].map((v, i) => cell(v, { width: colW3[i], shading: i === 0 ? GRAY : undefined })),
    ["学习率策略", "MultiStepLR，milestones=[12, 17], gamma=0.1"].map((v, i) => cell(v, { width: colW3[i] })),
    ["训练轮数", "20 Epochs"].map((v, i) => cell(v, { width: colW3[i], shading: i === 0 ? GRAY : undefined })),
    ["输入尺寸", "短边800，长边不超过1333（保持宽高比）"].map((v, i) => cell(v, { width: colW3[i] })),
    ["数据增强", "无（仅基础尺寸调整和归一化）"].map((v, i) => cell(v, { width: colW3[i], shading: i === 0 ? GRAY : undefined })),
    ["训练设备", "NVIDIA GeForce RTX 4060（8GB）"].map((v, i) => cell(v, { width: colW3[i] })),
  ].map(row => new TableRow({ children: row })),
}));

// ===== 五、训练结果与对比 =====
children.push(emptyLine());
children.push(heading1("五、训练结果与对比"));

children.push(heading2("5.1 Faster R-CNN + RSP 训练结果"));
children.push(para("经过20轮训练，模型的最佳验证指标如下："));
children.push(emptyLine());
const colW5 = [2200, 2200, 2200, 2200];
children.push(new Table({
  width: { size: 8800, type: WidthType.DXA },
  columnWidths: colW5,
  rows: [
    ["指标", "mAP@50:95", "mAP@50", "mAP@75"].map((v, i) => cell(v, { width: colW5[i], bold: true, shading: BLUE, color: "FFFFFF", align: AlignmentType.CENTER })),
    ["最佳值", "0.6583", "0.8638", "0.8028"].map((v, i) => cell(v, { width: colW5[i], align: AlignmentType.CENTER, shading: i === 0 ? GRAY : undefined })),
    ["达到轮次", "第18轮", "第18轮", "第18轮"].map((v, i) => cell(v, { width: colW5[i], align: AlignmentType.CENTER })),
  ].map(row => new TableRow({ children: row })),
}));
children.push(emptyLine());
children.push(para("训练损失从第1轮的0.8101持续下降至第20轮的0.1646，收敛情况良好。验证mAP在第18轮达到峰值后趋于稳定，未出现明显过拟合。"));

children.push(heading2("5.2 与YOLO系列模型对比"));
children.push(para("将Faster R-CNN + RSP与项目中使用过的YOLO系列模型（YOLO11m、YOLOv8s、YOLOv12s、YOLO11s、YOLO11n）进行对比，综合指标如下："));
children.push(emptyLine());

const colW4 = [1800, 1300, 1300, 1300, 1300, 1300, 700];
children.push(new Table({
  width: { size: 9000, type: WidthType.DXA },
  columnWidths: colW4,
  rows: [
    ["模型", "mAP@50", "mAP@50:95", "参数量", "模型大小", "训练轮数", "增强"].map((v, i) => cell(v, { width: colW4[i], bold: true, shading: BLUE, color: "FFFFFF", align: AlignmentType.CENTER })),
    ["YOLO11m", "0.9356", "0.7701", "20.0M", "38.7MB", "198 ep", "有"].map((v, i) => cell(v, { width: colW4[i], align: AlignmentType.CENTER, shading: i < 2 ? "E8F5E9" : (i === 0 ? GRAY : undefined) })),
    ["YOLOv8s", "0.9356", "0.7650", "11.2M", "21.5MB", "180 ep", "有"].map((v, i) => cell(v, { width: colW4[i], align: AlignmentType.CENTER, shading: i < 2 ? "E8F5E9" : undefined })),
    ["YOLOv12s", "0.9217", "0.7511", "—", "17.9MB", "144 ep", "无"].map((v, i) => cell(v, { width: colW4[i], align: AlignmentType.CENTER, shading: i === 0 ? GRAY : undefined })),
    ["YOLO11s", "0.9247", "0.7598", "—", "18.3MB", "187 ep", "无"].map((v, i) => cell(v, { width: colW4[i], align: AlignmentType.CENTER })),
    ["YOLO11n", "0.9267", "0.7508", "2.6M", "5.2MB", "199 ep", "无"].map((v, i) => cell(v, { width: colW4[i], align: AlignmentType.CENTER, shading: i === 0 ? GRAY : undefined })),
    ["FRCNN+RSP", "0.8638", "0.6583", "41.4M", "158.5MB", "20 ep", "无"].map((v, i) => cell(v, { width: colW4[i], align: AlignmentType.CENTER, shading: "FFF3E0", color: "E65100" })),
  ].map(row => new TableRow({ children: row })),
}));
children.push(emptyLine());
children.push(para([{ text: "对比分析：", bold: true }, { text: "YOLO系列模型在本数据集上表现出色。YOLO11m和YOLOv8s均达到mAP@50=93.56%的顶尖水平，其中YOLOv8s仅21.5MB的模型大小提供了最佳的性价比。Faster R-CNN + RSP的mAP@50为86.38%，与YOLO最佳结果存在约7个百分点的差距。差距主要来自三个方面：①训练轮数不足（20轮 vs YOLO的144~199轮）；②未使用数据增强（YOLO使用了HSV扰动、翻转等增强手段）；③两阶段检测器的训练本身需要更多迭代才能充分发挥性能。" }]));

// ===== 六、结论与展望 =====
children.push(heading1("六、结论与展望"));
children.push(heading2("6.1 结论"));
children.push(para("本实验成功将RSP遥感预训练权重加载到torchvision Faster R-CNN框架中，构建了一套完整的遥感目标检测训练流程。实验结果表明："));
children.push(emptyLine());
children.push(bullet([{ text: "RSP权重成功加载：", bold: true }, { text: "RSP-ResNet-50-E300的state_dict与torchvision ResNet-50完全兼容，320个键名全部对齐，可零映射直接加载到backbone.body。" }]));
children.push(bullet([{ text: "训练稳定收敛：", bold: true }, { text: "20轮训练中损失从0.81下降至0.16，验证mAP在第18轮达到峰值0.6583后趋于稳定，未出现过拟合。" }]));
children.push(bullet([{ text: "与YOLO存在差距：", bold: true }, { text: "在相同数据集上，YOLO系列（特别是YOLO11m和YOLOv8s）的检测精度显著优于Faster R-CNN + RSP，主要优势来自更充分的训练迭代和数据增强策略。" }]));

children.push(heading2("6.2 展望与改进方向"));
children.push(para("为进一步提升Faster R-CNN + RSP的检测性能，可以从以下几个方面进行优化："));
children.push(emptyLine());
children.push(bullet([{ text: "增加训练轮数：", bold: true }, { text: "当前仅训练20轮，远未达到模型收敛上限。建议增加至100~200轮并配合早停机制，观察精度能否进一步提升。" }]));
children.push(bullet([{ text: "引入数据增强：", bold: true }, { text: "添加随机翻转、HSV色彩抖动、平移缩放等数据增强手段，可以有效提升模型的泛化能力，特别是对遥感图像中常见的旋转不变性需求。" }]));
children.push(bullet([{ text: "提升输入分辨率：", bold: true }, { text: "当前输入尺寸为800×1333，对于遥感图像中的小目标（如飞机）可能分辨率不足。可尝试提升至1024×1024或更大。" }]));
children.push(bullet([{ text: "使用更强的backbone：", bold: true }, { text: "RSP提供了ResNet-101版本，参数量更大、特征提取能力更强，理论上能带来精度提升。" }]));
children.push(bullet([{ text: "加载检测预训练权重：", bold: true }, { text: "目前仅加载了RSP的分类预训练权重，如果未来RSP团队发布基于检测任务的预训练权重（如RSP-Faster R-CNN），预计会有更显著的提升。" }]));

children.push(emptyLine());
children.push(emptyLine());
children.push(new Paragraph({
  spacing: { before: 400, after: 200 },
  alignment: AlignmentType.CENTER,
  children: [new TextRun({ text: "— 文档结束 —", font: "SimSun", size: 22, color: "999999" })],
}));

// ===== 构建文档 =====
const doc = new Document({
  styles: {
    default: {
      document: { run: { font: "SimSun", size: 24 } },
    },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 32, bold: true, font: "SimHei", color: DARK },
        paragraph: { spacing: { before: 360, after: 200 }, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 28, bold: true, font: "SimHei", color: BLUE },
        paragraph: { spacing: { before: 280, after: 160 }, outlineLevel: 1 } },
    ],
  },
  numbering: {
    config: [
      { reference: "bullets",
        levels: [{ level: 0, format: LevelFormat.BULLET, text: "\u2022", alignment: AlignmentType.LEFT,
          style: { paragraph: { indent: { left: 720, hanging: 360 } } } }] },
    ],
  },
  sections: [{
    properties: {
      page: {
        size: { width: 11906, height: 16838 },
        margin: { top: 1440, right: 1440, bottom: 1440, left: 1440 },
      },
    },
    headers: {
      default: new Header({
        children: [new Paragraph({
          alignment: AlignmentType.RIGHT,
          children: [new TextRun({ text: "Faster R-CNN + RSP 技术说明", font: "SimSun", size: 18, color: "999999" })],
        })],
      }),
    },
    footers: {
      default: new Footer({
        children: [new Paragraph({
          alignment: AlignmentType.CENTER,
          children: [new TextRun({ text: "第 ", font: "SimSun", size: 18, color: "999999" }),
                     new TextRun({ children: [PageNumber.CURRENT], font: "SimSun", size: 18, color: "999999" }),
                     new TextRun({ text: " 页", font: "SimSun", size: 18, color: "999999" })],
        })],
      }),
    },
    children,
  }],
});

const outPath = "d:\\Kilig\\PycharmProjects\\PythonProject23\\Faster_RCNN_RSP_技术说明.docx";
Packer.toBuffer(doc).then(buf => {
  fs.writeFileSync(outPath, buf);
  console.log("文档已生成: " + outPath);
});
