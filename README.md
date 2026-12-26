# 光学遥感卫星目标检测（Remote Sensing Object Detection）

基于 Ultralytics YOLO 系列的光学遥感卫星陆上目标检测比赛项目：包含多模型训练与对比、多种改进方案实验（损失函数 / Neck / 稀有类数据增强 / 舰船域预训练 / NBBOX）、Faster R-CNN + RSP-ResNet-50 对比、比赛加权评分仿真、Flask Web 演示平台以及 Docker 封装。

## 任务与类别

25 类目标：

| 类别组 | 类别 |
|---|---|
| 舰船（4 类） | `HM` `LQS` `QHS` `MS` |
| 飞机（20 类） | `A1_SU-35` ~ `A20_SU-24`（F-16、B-52、TU-160 等 20 型机型） |
| 发射车（1 类） | `FSC` |

数据集类别分布极不均衡（最稀有的 `HM` 仅 25 例，最多的 `A16_FA-18` 有 2147 例，约 85.9:1），且存在大量小目标。

## 目录结构

```
PythonProject23/
├── app.py                      # Flask Web 推理平台（大图滑窗分块 + NMS 合并）
├── templates/ static/          # Web 前端页面与静态资源
├── train.py                    # YOLO11 训练脚本（根目录版）
├── train_faster_rcnn.py        # Faster R-CNN + RSP-ResNet-50 训练脚本
├── convert_yolo_to_coco.py     # YOLO 标注 -> COCO JSON（供 torchvision 使用）
├── load_rsp_weights.py         # RSP-ResNet-50 遥感预训练权重加载
├── check_weights.py            # 权重文件检查
├── plot_model_comparison.py    # 模型对比图
├── plot_training_curves.py     # 训练曲线
├── plot_total_loss_all.py      # 总损失曲线
├── generate_report.py          # 报告生成
├── create_docx.js              # Word 报告排版脚本
├── auto_resume.bat             # 训练断点自动续跑
├── run_faster_rcnn.bat         # Faster R-CNN 训练启动脚本
├── 打包/                        # Docker 交付封装
│   ├── Dockerfile              # CUDA 12.1 + micromamba 推理镜像
│   ├── nbbox_aug.py            # NBBOX 噪声框数据增强（移植自 GRSL 2025）
│   ├── train(1).py             # 完整训练脚本（基于 weights116 微调）
│   └── train(2).py             # 完整训练脚本（支持 NBBOX 增强 / 断点续训 / 自动评估）
└── model/
    ├── train.py                # YOLO11 训练脚本（model 目录版）
    ├── custom_loss.py          # Hybrid NWD + CIoU 尺度自适应混合损失
    ├── adml_loss.py            # ADML 自适应调制损失
    ├── atfl_loss.py            # ATFL 自适应阈值 Focal Loss（分类损失）
    ├── bifpn_neck.py           # BiFPN 加权双向特征金字塔 Neck
    ├── pretrain_ship.py        # 舰船数据集预训练 -> pretrained_ship.pt
    ├── predict.py              # 推理脚本
    ├── predict_weights116.py   # weights116 权重推理 / 评估
    ├── eval_metrics.py         # 精确指标评估（P / R / mAP50 / mAP75 / mAP50-95 / 每类 AP）
    ├── competition_score.py    # 比赛加权评分 + 最优置信度阈值扫描
    ├── compare_top5.py         # Top5 模型统一评估对比
    ├── run_eval_and_score.ps1  # 一键评估 + 比赛评分（PowerShell）
    ├── run_nbbox_eval.ps1      # NBBOX 模型批量评估
    ├── _chart_data.json        # 各实验指标汇总数据
    ├── top5_compare.csv        # Top5 模型 test 集对比结果
    ├── model_comparison*.png   # 模型对比图
    ├── model/
    │   ├── weights*/           # 各次训练实验（保留 args.yaml / results.csv）
    │   ├── weights/weights/    # 稀有类 Copy-Paste 增强 Plan-A 脚本与说明
    │   └── pretrained_ship/    # 舰船预训练实验配置与指标
    ├── faster_rcnn_rsp/        # Faster R-CNN + RSP 训练日志与曲线
    └── run/                    # 训练配置
```

## 改进方案与实验

| 实验 | 位置 | 内容 |
|---|---|---|
| baseline | `weights1` | YOLO11m 默认配置 |
| 文档改进 | `weights15` | 按文档改进配置训练（279 epochs） |
| NWD 混合损失 | `custom_loss.py` / `weights16` | Hybrid NWD + CIoU 尺度自适应损失 |
| ADML | `adml_loss.py` / `weights17` | 自适应调制损失 |
| BiFPN Neck | `bifpn_neck.py` / `weights18` | 加权双向特征金字塔 |
| 舰船域预训练 | `pretrain_ship.py` / `weights115` | 先在新舰船数据集上训练得到 `pretrained_ship.pt`，再迁移微调主数据集 |
| 全量增强 | `weights110` / `weights116` | data / data2 全量增强重训 |
| 稀有类 Copy-Paste | `model/model/weights/weights/train_planA.py` | Plan-A：稀有类优先采样 + 小目标尺度抖动（仅检测框实现） |
| NBBOX 噪声框增强 | `打包/nbbox_aug.py` | 移植自 [unique-chan/NBBOX](https://github.com/unique-chan/NBBOX)（IEEE GRSL 2025），适配 YOLO HBB 管线 |
| Faster R-CNN + RSP | `train_faster_rcnn.py` | torchvision Faster R-CNN + RSP-ResNet-50 遥感预训练权重 |

## 主要结果

### Top5 模型（data2 test 集）

来源：`model/top5_compare.csv`

| 模型 | P | R | mAP50 | mAP75 | mAP50-95 | 耗时(s) |
|---|---|---|---|---|---|---|
| YOLO11m（文档改进） | 0.9678 | 0.9174 | 0.9571 | 0.9277 | 0.8424 | 64.8 |
| YOLO11m + 舰船预训练 | 0.9657 | 0.9465 | **0.9790** | 0.9592 | **0.8569** | 63.1 |
| YOLOv8m | 0.9716 | 0.9130 | 0.9594 | 0.9444 | 0.8556 | 63.5 |
| YOLO11m + data2 全量增强 | 0.9638 | **0.9507** | **0.9795** | **0.9594** | 0.8342 | 65.7 |
| YOLO11m + 全量增强 | 0.9561 | 0.9164 | 0.9651 | 0.9332 | 0.8245 | 64.7 |

### 全部实验（验证集）

来源：`model/_chart_data.json`

| 模型 | 实验目录 | P | R | mAP50 | mAP50-95 | epochs |
|---|---|---|---|---|---|---|
| YOLO11m（文档改进） | weights15 | 0.95872 | 0.92639 | 0.94634 | 0.77792 | 279 |
| YOLOv8m | weights12 | 0.96126 | 0.92370 | 0.94276 | 0.77458 | 280 |
| YOLO11m（baseline） | weights1 | 0.94653 | 0.91904 | 0.93935 | 0.77006 | 228 |
| YOLO11l（CIoU） | weights19 | 0.95174 | 0.92164 | 0.94361 | 0.76997 | 192 |
| YOLOv8s | weights13 | 0.95336 | 0.92171 | 0.93994 | 0.76502 | 210 |
| YOLO11s | weights14（yolo11s 未） | 0.94881 | 0.90648 | 0.92810 | 0.75978 | 217 |
| YOLOv12s | weights13（yolov12s 未） | 0.94377 | 0.90724 | 0.92411 | 0.75106 | 174 |
| YOLO11n（CIoU 基线） | weights1（yolo11n 未） | 0.93936 | 0.90793 | 0.93340 | 0.75079 | 229 |
| YOLO11n + NWD | weights16 | 0.94454 | 0.90289 | 0.92920 | 0.74599 | 300 |
| YOLO11n + BiFPN | weights18 | 0.92718 | 0.89323 | 0.91813 | 0.73645 | 181 |
| YOLO11n + ADML | weights17 | 0.91382 | 0.87611 | 0.90566 | 0.72513 | 232 |

## 比赛评分公式

实现见 `model/competition_score.py`：

```
Recall 得分:   r <= 0.85: S_r = r / 0.85 * 60
              r >  0.85: S_r = 60 + (r - 0.85) / 0.15 * 40
误检率得分:    f <= 0.2 : S_f = 100 - f / 0.2 * 40
              f >  0.2 : S_f = 60 - (f - 0.2) / 0.8 * 60
推理时间得分:  t <= 20ms: S_t = 100 - t / 20 * 20 ；t > 20ms: S_t = 0
总分 = 3/7 * S_r + 3/7 * S_f + 1/7 * S_t
```

脚本以 `conf=0.001` 推理一次保存所有候选框，再在 `0.05 ~ 0.95` 阈值上扫描，按 IoU>=0.5 匹配计算 Recall 与误检率（1 - Precision），找出总分最高的置信度阈值。

## 快速开始

### 环境

```bash
python >= 3.10
pip install ultralytics torch torchvision flask opencv-python numpy pillow matplotlib tqdm
```

### 训练

```bash
# YOLO11 系列（数据集放置到 data/data/ 并配置 dataset.yaml）
python train.py

# Faster R-CNN + RSP-ResNet-50
python convert_yolo_to_coco.py
python train_faster_rcnn.py
```

### 评估与比赛评分

```bash
# 精确指标
python model/eval_metrics.py --model <权重路径> --split test

# 比赛加权评分（自动扫描最优 conf）
python model/competition_score.py --weights <权重路径> --name <模型名>

# Top5 批量对比
python model/compare_top5.py
```

### Web 演示

```bash
python app.py
# 浏览器打开 http://127.0.0.1:5000
```

功能：上传图片（<=20MB），小于 2000px 直接推理，否则 640 滑窗（重叠率 0.3）分块推理并 NMS 合并，返回检测框可视化与舰船 / 飞机 / 发射车统计。

### Docker 封装

```bash
docker build -t rsod-detector -f 打包/Dockerfile .
```

## 未上传内容说明

以下内容体积过大或按要求不纳入 Git（已在 `.gitignore` 中排除），需要时放回对应路径即可复现：

| 内容 | 路径 | 原因 |
|---|---|---|
| 数据集 | `data/`、`data2/`、`model/ship_pretrain_data/` | 约 23GB |
| 模型权重与导出 | `*.pt`、`*.pth`、`*.onnx`、`*.zip`（含 `model/rsp_weights/`、`model/weights (4)/`） | 约 22GB，单文件超出 GitHub 100MB 限制 |
| 推理输出图片 | `model/predict_results*/` | 约 1GB |
| 验证输出图表 | `runs/` | 约 94MB，验证时自动生成可复现 |
| 报告与文档 | 根目录 `*.docx`、`*.pdf`、`打包/*.docx` | 按要求不上传 |
| 各实验目录中的图片与权重 | `model/model/weights*/`（仅保留 `args.yaml`、`results.csv` 及脚本） | 体积过大 |

## 参考

- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
- [NBBOX: Noisy Bounding Box Improves Remote Sensing Object Detection (IEEE GRSL 2025)](https://github.com/unique-chan/NBBOX)
- Faster R-CNN + RSP-ResNet-50 遥感预训练权重（`load_rsp_weights.py`）
