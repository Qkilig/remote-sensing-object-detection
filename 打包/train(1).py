# -*- coding: utf-8 -*-
"""
YOLO11m 遥感目标检测 完整训练脚本
============================================
用途: 基于 weights116/best.pt 在自定义数据集(data/data/dataset.yaml)上训练/微调,
      默认 300 轮、batch=8、GPU(device=0)、输出到 model/,
      可选 NBBOX 数据增强, 支持断点续训, 训练后自动评估。

用法示例:
  # 1) 默认配置直接训练 (起点=weights116/best.pt, 300轮, batch=8, GPU)
  python train(1).py --name weights117

  # 2) 启用 NBBOX 增强 (论文方法, 可选)
  python train.py --model expand_best.pt --data data.yaml --name nbbox_run --epochs 10 --nbbox

  # 3) 断点续训 (从上次的 last.pt 继续)
  python train.py --name myrun --resume

  # 4) 解冻骨干全量微调 + 更高分辨率
  python train.py --model expand_best.pt --data data.yaml --name full --epochs 20 --freeze 0 --imgsz 768

依赖: pip install ultralytics (含 torch, opencv, pyyaml 等)
"""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("PYTHONIOENCODING", "utf-8")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch


# ========== 路径与训练配置（效仿 model/train.py，自动适配，不用管当前目录） ==========
BASE_DIR = Path(__file__).resolve().parent.parent  # PythonProject23/

MODEL_WEIGHTS = str(BASE_DIR / "model" / "model" / "weights116" / "weights" / "best.pt")  # 起始权重: weights116/best.pt
DATA_YAML = str(BASE_DIR / "data" / "data" / "dataset.yaml")  # 数据集配置
EPOCHS = 300                     # 训练轮数
BATCH = 8                        # 批次大小（RTX4060 8GB显存，16会OOM）
IMSZ = 640                       # 输入图像尺寸（保持标准尺寸）
WORKERS = 4                      # 数据加载线程数
DEVICE = 0                       # GPU设备号 (0=第一张显卡)
PROJECT = str(BASE_DIR / "model")  # 保存路径（绝对路径，不受运行目录影响）


# ========== NBBOX 增强 (可选) ==========
def apply_nbbox(nbbox_cfg):
    """将 NBBOX 注入 ultralytics 训练管线 (仅NBBOX开启时调用)"""
    from nbbox_aug import patch_yolodataset
    patch_yolodataset(nbbox_cfg)
    print(f"[NBBOX] 已启用 -> {nbbox_cfg}")


# ========== 数据校验 ==========
def check_data(yaml_path):
    if not os.path.exists(yaml_path):
        raise FileNotFoundError(f"数据集 yaml 不存在: {yaml_path}")
    import yaml
    with open(yaml_path, encoding="utf-8") as f:
        d = yaml.safe_load(f)
    if "train" not in d or "val" not in d:
        raise ValueError("yaml 必须含 train 和 val 字段")
    if "nc" not in d or "names" not in d:
        raise ValueError("yaml 必须含 nc 和 names")
    print(f"[数据] nc={d['nc']}, 类别数={len(d['names'])}")
    print(f"[数据] path={d.get('path')}")
    print(f"[数据] train={d.get('train')}")
    print(f"[数据] val={d.get('val')}")
    return d


# ========== 训练 ==========
def train(args):
    torch.set_num_threads(args.threads)
    from ultralytics import YOLO

    # 1) 断点续训
    if args.resume:
        last = os.path.join(args.project, args.name, "weights", "last.pt")
        if not os.path.exists(last):
            raise FileNotFoundError(f"无 last.pt 可恢复: {last}")
        print(f"[RESUME] {last}")
        model = YOLO(last)
        model.train(resume=True)
        return os.path.join(args.project, args.name, "weights", "best.pt")

    # 2) 校验数据
    if not args.data:
        raise ValueError("训练必须用 --data 指定数据集 yaml")
    check_data(args.data)

    # 3) 可选 NBBOX
    if args.nbbox:
        from nbbox_aug import NoisyBBox  # 确保存在
        nbbox_cfg = dict(
            scale_range=tuple(float(x) for x in args.scale.split(",")),
            angle_range=tuple(int(x) for x in args.angle.split(",")),
            translate_range=tuple(int(x) for x in args.translate.split(",")),
            threshold=args.threshold,
            isotropically_rescaled=True,
            isotropically_translated=False,
        )
        apply_nbbox(nbbox_cfg)
    else:
        apply_nbbox(None)

    # 4) 加载模型并训练
    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        lr0=args.lr0,
        lrf=args.lrf,
        seed=args.seed,
        workers=args.workers,
        device=args.device,
        cache=args.cache,
        freeze=args.freeze,
        optimizer=args.optimizer,
        close_mosaic=args.close_mosaic,
        patience=args.patience,
        plots=True,
        exist_ok=True,
        name=args.name,
        project=args.project,
    )
    best = os.path.join(args.project, args.name, "weights", "best.pt")

    # 5) 训练后自动评估 (在 yaml 的 val 上)
    if args.eval_after:
        print(f"\n[EVAL] 训练完成, 在 val 集评估 {best} ...")
        m = YOLO(best).val(data=args.data, split="val", imgsz=args.imgsz,
                          conf=0.001, iou=0.7, verbose=False)
        print(f"[EVAL] mAP50-95={m.box.map:.4f}  mAP50={m.box.map50:.4f}  "
              f"P={m.box.mp:.4f}  R={m.box.mr:.4f}")
    return best


def main():
    ap = argparse.ArgumentParser(description="YOLO11m 遥感检测训练")
    ap.add_argument("--model", default=MODEL_WEIGHTS, help="起始权重 (默认 weights116/best.pt)")
    ap.add_argument("--data", default=DATA_YAML, help="数据集 yaml 路径 (默认 data/data/dataset.yaml)")
    ap.add_argument("--name", default="run", help="本次训练名 (输出到 <project>/<name>/)")
    ap.add_argument("--project", default=PROJECT, help="训练输出根目录")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--batch", type=int, default=BATCH)
    ap.add_argument("--imgsz", type=int, default=IMSZ)
    ap.add_argument("--lr0", type=float, default=0.0005)
    ap.add_argument("--lrf", type=float, default=0.01)
    ap.add_argument("--optimizer", default="AdamW")
    ap.add_argument("--freeze", type=int, default=10, help="冻结前 N 层; 0=全量微调")
    ap.add_argument("--cache", default="disk", help="缓存: disk/ram/None")
    ap.add_argument("--workers", type=int, default=WORKERS)
    ap.add_argument("--device", default=DEVICE, help="GPU设备号 (0=第一张显卡)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--close-mosaic", type=int, default=2, help="最后N轮关闭mosaic")
    ap.add_argument("--patience", type=int, default=0, help="早停轮数(0=关闭)")
    ap.add_argument("--threads", type=int, default=16, help="CPU 线程数")
    ap.add_argument("--eval-after", action="store_true", help="训练后在val集评估")
    # NBBOX
    ap.add_argument("--nbbox", action="store_true", help="启用 NBBOX 增强")
    ap.add_argument("--scale", default="0.7,1.0")
    ap.add_argument("--angle", default="-2,2")
    ap.add_argument("--translate", default="-2,2")
    ap.add_argument("--threshold", type=float, default=16.0)
    # Resume
    ap.add_argument("--resume", action="store_true", help="从上次断点续训")
    args = ap.parse_args()

    try:
        best = train(args)
        print("\n✅ 训练完成, 最佳权重:", os.path.abspath(best))
    except Exception as e:
        print(f"\n❌ 训练失败: {e}")
        raise


if __name__ == "__main__":
    main()
