# Plan-A 增强：稀有类 + 小目标双偏置 Copy-Paste（检测任务）

在 ultralytics-main (8.4.89) 中新增的检测专用数据增强。原版 ultralytics 的 `CopyPaste`
依赖 `instances.segments`，对纯检测数据集是空操作；本增强直接基于边界框实现，并加入
**稀有类优先采样** 与 **小目标尺度抖动**，专门针对本项目 85.9:1 的类别不均衡
（HM 25 例 vs A16_FA-18 2147 例）和小目标弱类（QHS/MS）。

## 一、改动的文件（共 3 个）

| 文件 | 改动 |
|---|---|
| `ultralytics/cfg/default.yaml` | 新增 6 个超参 |
| `ultralytics/cfg/__init__.py` | 新超参注册进 CLI 类型检查集合 |
| `ultralytics/data/augment.py` | 新增 `RareCopyPaste` 类；`v8_transforms` 注册 |

原文件备份在 `weights/_backup_ultralytics/`（default.yaml.bak / augment.py.bak）。
如需回滚：用备份覆盖即可（cfg/__init__.py 的改动可用 `planA.patch` 反向应用）。

## 二、新增超参说明

| 超参 | 默认 | 说明 |
|---|---|---|
| `rare_copy_paste` | 0.0 | 增强概率（0=关闭）。建议 0.3~0.6 |
| `rare_power` | 1.0 | 稀有类权重指数：`权重=(最多类数/该类数)^rare_power`，越大越偏向稀有类（0=完全随机） |
| `rare_small_thr` | 900.0 | 面积(px²)阈值，小于它的捐赠实例会被放大（约 30×30 @640）。0=关闭小目标抖动 |
| `rare_scale_range` | [1.0, 1.5] | 小目标放大倍数范围 |
| `rare_ioa` | 0.3 | 粘贴时与已有目标的 IoA 上限（避重叠） |
| `rare_n_donors` | 1 | 每次增强抽取的捐赠图数量 |

## 三、使用方法（GPU 机器）

**前提**：把改好的 `ultralytics-main` 同步到 GPU 机器（三个文件 + 可选的 planA.patch），
并安装为 editable（`pip install -e ultralytics-main`）。

### 方式一：训练脚本

```bash
# 基线
python train_baseline.py --data /path/to/data2/data/dataset.yaml --epochs 200 --batch 16

# Plan-A（增强）
python train_planA.py --data /path/to/data2/data/dataset.yaml --epochs 200 --batch 16
```

### 方式二：CLI 命令

```bash
# 基线
yolo train model=yolo11m.pt data=/path/to/data2/data/dataset.yaml \
  epochs=200 imgsz=640 batch=16 mosaic=1.0 mixup=0.0 copy_paste=0.0 rare_copy_paste=0.0

# Plan-A
yolo train model=yolo11m.pt data=/path/to/data2/data/dataset.yaml \
  epochs=200 imgsz=640 batch=16 mosaic=1.0 mixup=0.0 copy_paste=0.0 \
  rare_copy_paste=0.5 rare_power=1.0 rare_small_thr=900 rare_scale_range=1.0,1.6 \
  rare_ioa=0.3 rare_n_donors=1
```

### 方式三：从断点继续/在已有训练上追加

```bash
yolo train model=runs/planA_ab/planA/weights/last.pt data=... \
  epochs=300 rare_copy_paste=0.5 ...   # 续训时增强参数自动沿用
```

## 四、参数调优建议

- **先跑 50 epoch 小实验**对比 baseline vs planA（用相同随机种子保证可比）。
- `rare_power`：1.0 起调；若 HM/LQS 提升不明显可升到 1.5~2.0；若大目标类掉点则降到 0.5。
- `rare_small_thr`：按 imgsz 调整——640 下 900px²≈30×30 目标；1024 下建议 2000~2500。
- `rare_scale_range`：1.0~1.6 保守；小目标极小时可到 1.0~2.0。
- **两个控制组**：A) 纯稀有类偏置（rare_power=1.0, small_thr=0）；B) 双偏置（默认）。
  分别对比可定位是哪部分在起作用。

## 五、验证增强是否生效（本地已跑通）

```bash
# 冒烟测试: 单元验证 + 真实数据集管线验证 + 预览图
python _smoke_rarecp.py
# 预览图输出: weights/_rarecp_preview/ (红框=粘贴/新增目标)
```

## 六、注意

1. **val 集问题**：本机 `数据集/data/images/val` 为空（yaml 里 `val: image4s/val` 还是笔误）。
   正式 A/B 训练前，请把 `数据集/test`（258 张带标签）配成 val，或在 data2 上重建 val 划分，
   否则 val mAP 不可信。
2. 本增强只影响**训练**，推理脚本与已有 best.pt 完全不受影响。
3. `close_mosaic` 阶段（最后 10 epoch）Mosaic 关闭，RareCopyPaste 不受影响，仍按概率生效。
