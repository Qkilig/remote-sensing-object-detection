"""
Faster R-CNN + RSP-ResNet-50 遥感目标检测训练脚本
基于 torchvision，支持 RSP 遥感预训练权重加载
"""
import os
import sys
import json
import time
import copy
import math
import ssl
import argparse
from pathlib import Path
from datetime import datetime

# Windows SSL 证书兼容性处理
ssl._create_default_https_context = ssl._create_unverified_context

# 取消 stdout/stderr 缓冲（后台运行时也能看到实时输出）
sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import MultiStepLR, CosineAnnealingLR

import torchvision
from torchvision.models.detection import fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
import torchvision.transforms as T
from torchvision.transforms import functional as F

from PIL import Image
import numpy as np
from tqdm import tqdm

# ======================== 配置 ========================
class Config:
    # 路径
    DATA_DIR = Path(r"D:\Kilig\PycharmProjects\PythonProject23\data\data")
    COCO_ANN_DIR = Path(r"D:\Kilig\PycharmProjects\PythonProject23\data\data\coco_annotations")
    RSP_WEIGHT_PATH = Path(r"D:\Kilig\PycharmProjects\PythonProject23\model\rsp_weights\rsp_resnet50_e300.pth")
    OUTPUT_DIR = Path(r"D:\Kilig\PycharmProjects\PythonProject23\model\faster_rcnn_rsp")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 类别
    NUM_CLASSES = 25  # 不包括背景，torchvision 会自动加1

    # 训练参数
    EPOCHS = 300
    BATCH_SIZE = 2       # RTX4060 8GB，batch=2 比较安全
    NUM_WORKERS = 4
    LR = 0.005           # 初始学习率
    MOMENTUM = 0.9
    WEIGHT_DECAY = 0.0005
    MILESTONES = [40, 80]  # 学习率下降节点（300轮）
    GAMMA = 0.1

    # 早停
    PATIENCE = 10        # 验证mAP连续10轮不提升则停止

    # 图像尺寸（Faster R-CNN 的 min_size / max_size）
    MIN_SIZE = 800
    MAX_SIZE = 1333

    # 保存
    SAVE_INTERVAL = 10    # 每 N 轮保存一次
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ======================== 数据集 ========================
class CocoDetectionDataset(Dataset):
    """读取 COCO JSON 格式的数据集"""
    def __init__(self, img_dir, ann_file, transforms=None):
        self.img_dir = img_dir
        self.transforms = transforms

        with open(ann_file, "r") as f:
            self.coco = json.load(f)

        # 建立 image_id -> 图片信息 的映射
        self.img_id_to_info = {img["id"]: img for img in self.coco["images"]}
        # 建立 image_id -> annotations 的映射
        self.img_id_to_anns = {}
        for ann in self.coco["annotations"]:
            img_id = ann["image_id"]
            if img_id not in self.img_id_to_anns:
                self.img_id_to_anns[img_id] = []
            self.img_id_to_anns[img_id].append(ann)

        self.image_ids = sorted(self.img_id_to_info.keys())
        # 类别映射: category_id (COCO) -> category_id (模型, 0-based)
        self.cat_map = {cat["id"]: i for i, cat in enumerate(self.coco["categories"])}

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        img_id = self.image_ids[idx]
        img_info = self.img_id_to_info[img_id]

        # 加载图片
        img_path = self.img_dir / img_info["file_name"]
        image = Image.open(img_path).convert("RGB")

        # 获取标注
        anns = self.img_id_to_anns.get(img_id, [])
        boxes = []
        labels = []
        for ann in anns:
            x, y, w, h = ann["bbox"]
            # 过滤无效框
            if w <= 0 or h <= 0:
                continue
            boxes.append([x, y, x + w, y + h])
            labels.append(self.cat_map[ann["category_id"]])

        if len(boxes) == 0:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
        else:
            boxes = torch.as_tensor(boxes, dtype=torch.float32)
            labels = torch.as_tensor(labels, dtype=torch.int64)

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([img_id]),
            "area": torch.as_tensor([ann["area"] for ann in anns], dtype=torch.float32) if anns else torch.zeros(0),
            "iscrowd": torch.zeros((len(anns),), dtype=torch.int64) if anns else torch.zeros(0),
        }

        if self.transforms is not None:
            image, target = self.transforms(image, target)

        return image, target


class Compose:
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, image, target):
        for t in self.transforms:
            image, target = t(image, target)
        return image, target


class ToTensor:
    def __call__(self, image, target):
        image = F.to_tensor(image)
        return image, target


class RandomHorizontalFlip:
    def __init__(self, prob=0.5):
        self.prob = prob

    def __call__(self, image, target):
        if torch.rand(1) < self.prob:
            w, h = image.size
            image = F.hflip(image)
            if "boxes" in target and len(target["boxes"]) > 0:
                boxes = target["boxes"]
                boxes[:, [0, 2]] = w - boxes[:, [2, 0]]
                target["boxes"] = boxes
        return image, target


def get_transform(train=True):
    transforms = [ToTensor()]
    if train:
        transforms.insert(0, RandomHorizontalFlip(0.5))
    return Compose(transforms)


# ======================== 模型 ========================
def build_model(num_classes, pretrained_backbone=True, rsp_weight_path=None):
    """构建 Faster R-CNN with ResNet-50-FPN，可选加载 RSP 权重"""
    weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT if pretrained_backbone else None
    model = fasterrcnn_resnet50_fpn(weights=weights)

    # 替换分类头（num_classes 是目标类别数，torchvision 内部会 +1 算背景）
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    if rsp_weight_path and rsp_weight_path.exists():
        print(f"加载 RSP 遥感预训练权重: {rsp_weight_path}")
        rsp_ckpt = torch.load(rsp_weight_path, map_location="cpu", weights_only=False)
        rsp_state = rsp_ckpt["model"]  # backbone 权重

        # RSP 权重键名: conv1.weight, layer1.0.conv1.weight, ...
        # torchvision backbone body 期望的键名: conv1.weight, layer1.0.conv1.weight, ...
        # 两者完全一致，直接加载到 backbone.body
        missing, unexpected = model.backbone.body.load_state_dict(rsp_state, strict=False)
        print(f"   backbone.body 加载完成: missing={len(missing)}, unexpected={len(unexpected)}")
        if len(unexpected) > 0:
            print(f"   (未使用的 RSP 键: fc.weight, fc.bias 等分类头)")
        if len(missing) > 0:
            print(f"   (模型中有但 RSP 没有的键: {missing[:5]}...)")

    return model


# ======================== 训练 ========================
def train_one_epoch(model, optimizer, data_loader, device, epoch, num_epochs):
    model.train()
    total_loss = 0
    num_batches = len(data_loader)

    pbar = tqdm(data_loader, desc=f"Epoch {epoch}/{num_epochs}")
    for images, targets in pbar:
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())

        optimizer.zero_grad()
        losses.backward()
        optimizer.step()

        loss_val = losses.item()
        total_loss += loss_val

        # 显示各损失分量
        loss_str = " | ".join([f"{k}: {v.item():.3f}" for k, v in loss_dict.items()])
        pbar.set_postfix_str(loss_str)

    avg_loss = total_loss / num_batches
    return avg_loss


@torch.inference_mode()
def evaluate(model, data_loader, device):
    """在验证集上计算 mAP"""
    model.eval()

    from torchvision.ops import box_convert
    from torchmetrics.detection.mean_ap import MeanAveragePrecision

    metric = MeanAveragePrecision(iou_type="bbox", class_metrics=False)

    for images, targets in tqdm(data_loader, desc="Validating"):
        images = [img.to(device) for img in images]
        outputs = model(images)

        for pred, target in zip(outputs, targets):
            pred_boxes = pred["boxes"].cpu()
            pred_scores = pred["scores"].cpu()
            pred_labels = pred["labels"].cpu()

            gt_boxes = target["boxes"].cpu()
            gt_labels = target["labels"].cpu()

            # 只保留高置信度的预测
            keep = pred_scores > 0.05
            if keep.sum() > 0:
                preds = [
                    dict(
                        boxes=pred_boxes[keep],
                        scores=pred_scores[keep],
                        labels=pred_labels[keep],
                    )
                ]
            else:
                preds = [dict(boxes=torch.empty((0, 4)), scores=torch.empty(0), labels=torch.empty(0, dtype=torch.int64))]

            targets_dict = [
                dict(
                    boxes=gt_boxes,
                    labels=gt_labels,
                )
            ]

            metric.update(preds, targets_dict)

    result = metric.compute()
    return {
        "mAP": result["map"].item(),
        "mAP_50": result["map_50"].item(),
        "mAP_75": result["map_75"].item(),
    }


def collate_fn(batch):
    return tuple(zip(*batch))


def main(resume_path=None):
    cfg = Config
    device = torch.device(cfg.DEVICE)
    print(f"使用设备: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}, 显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

    # ===== 数据集 =====
    print("\n加载数据集...")
    train_dataset = CocoDetectionDataset(
        img_dir=cfg.DATA_DIR / "images" / "train",
        ann_file=cfg.COCO_ANN_DIR / "train.json",
        transforms=get_transform(train=True),
    )
    val_dataset = CocoDetectionDataset(
        img_dir=cfg.DATA_DIR / "images" / "val",
        ann_file=cfg.COCO_ANN_DIR / "val.json",
        transforms=get_transform(train=False),
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.BATCH_SIZE,
        shuffle=True,
        num_workers=cfg.NUM_WORKERS,
        collate_fn=collate_fn,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.BATCH_SIZE,
        shuffle=False,
        num_workers=cfg.NUM_WORKERS,
        collate_fn=collate_fn,
        pin_memory=True,
    )

    print(f"训练集: {len(train_dataset)} 张, 验证集: {len(val_dataset)} 张")

    # ===== 模型 =====
    print("\n构建模型...")
    model = build_model(
        num_classes=cfg.NUM_CLASSES,
        pretrained_backbone=True,
        rsp_weight_path=cfg.RSP_WEIGHT_PATH,
    )
    model.to(device)

    # ===== 优化器 & 调度器 =====
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.SGD(params, lr=cfg.LR, momentum=cfg.MOMENTUM, weight_decay=cfg.WEIGHT_DECAY)
    scheduler = MultiStepLR(optimizer, milestones=cfg.MILESTONES, gamma=cfg.GAMMA)

    # ===== 断点续训 =====
    start_epoch = 1
    best_map = 0.0
    train_losses = []
    val_metrics = []
    no_improve_count = 0

    if resume_path:
        resume_path = Path(resume_path)
        if resume_path.exists():
            print(f"\n从检查点恢复: {resume_path}")
            ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
            ckpt_epoch = ckpt["epoch"]
            model.load_state_dict(ckpt["model_state_dict"])
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            # 调度器用新里程碑 [40,80] 重新创建，不加载旧状态
            scheduler = MultiStepLR(optimizer, milestones=cfg.MILESTONES, gamma=cfg.GAMMA)
            for _ in range(ckpt_epoch):
                scheduler.step()
            print(f"  调度器已重置为新里程碑 {cfg.MILESTONES}，当前LR: {optimizer.param_groups[0]['lr']:.6f}")
            start_epoch = ckpt_epoch + 1  # 从下一轮开始
            best_map = ckpt.get("best_map", 0.0)
            train_losses = ckpt.get("train_losses", [])
            val_metrics = ckpt.get("val_metrics", [])
            no_improve_count = ckpt.get("no_improve_count", 0)
            print(f"  已训练至第 {ckpt['epoch']} 轮，将从第 {start_epoch} 轮继续")
            if train_losses:
                print(f"  历史损失: {[f'{l:.4f}' for l in train_losses]}")
            if no_improve_count > 0:
                print(f"  早停计数: {no_improve_count}/{cfg.PATIENCE} (连续未提升轮数)")
        else:
            print(f"警告: 检查点 {resume_path} 不存在，从头开始训练")

    # ===== 训练循环 =====
    print(f"\n开始训练 {cfg.EPOCHS} 轮...")
    print(f"Batch Size: {cfg.BATCH_SIZE}, 初始 LR: {cfg.LR}")
    print(f"学习率下降: {cfg.MILESTONES}, gamma={cfg.GAMMA}")
    print(f"保存目录: {cfg.OUTPUT_DIR}\n")

    for epoch in range(start_epoch, cfg.EPOCHS + 1):
        current_lr = optimizer.param_groups[0]["lr"]
        print(f"\n{'='*60}")
        print(f"Epoch {epoch}/{cfg.EPOCHS}  LR: {current_lr:.6f}")
        print(f"{'='*60}")

        # 训练
        avg_loss = train_one_epoch(model, optimizer, train_loader, device, epoch, cfg.EPOCHS)
        train_losses.append(avg_loss)
        print(f"  平均损失: {avg_loss:.4f}")

        # 更新学习率
        scheduler.step()

        # 验证
        if epoch >= 5 or epoch % 2 == 0:
            print("  验证中...")
            metrics = evaluate(model, val_loader, device)
            val_metrics.append(metrics)
            print(f"  验证 mAP: {metrics['mAP']:.4f}, mAP@50: {metrics['mAP_50']:.4f}, mAP@75: {metrics['mAP_75']:.4f}")

            # 保存最佳模型 & 早停计数
            if metrics["mAP"] > best_map:
                best_map = metrics["mAP"]
                best_path = cfg.OUTPUT_DIR / "best_model.pth"
                torch.save(model.state_dict(), best_path)
                no_improve_count = 0
                print(f"  -> 保存最佳模型 (mAP={best_map:.4f}), 早停计数重置")
            else:
                no_improve_count += 1
                print(f"  -> mAP未提升 ({no_improve_count}/{cfg.PATIENCE})")

                # 早停判断
                if no_improve_count >= cfg.PATIENCE:
                    print(f"\n{'='*60}")
                    print(f"早停触发! 连续 {cfg.PATIENCE} 轮 mAP 未提升，停止训练")
                    print(f"最佳 mAP: {best_map:.4f}")
                    print(f"{'='*60}")
                    # 保存断点后再退出
                    ckpt_path = cfg.OUTPUT_DIR / f"checkpoint_early_stop_epoch{epoch}.pth"
                    torch.save({
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": scheduler.state_dict(),
                        "train_losses": train_losses,
                        "val_metrics": val_metrics,
                        "best_map": best_map,
                        "no_improve_count": no_improve_count,
                    }, ckpt_path)
                    print(f"  保存早停检查点: {ckpt_path}")
                    break

        # 定期保存检查点（含早停计数）
        if epoch % cfg.SAVE_INTERVAL == 0 or epoch == cfg.EPOCHS:
            ckpt_path = cfg.OUTPUT_DIR / f"checkpoint_epoch{epoch}.pth"
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "train_losses": train_losses,
                "val_metrics": val_metrics,
                "best_map": best_map,
                "no_improve_count": no_improve_count,
            }, ckpt_path)
            print(f"  -> 保存检查点: {ckpt_path}")

    # ===== 最终结果 =====
    print(f"\n{'='*60}")
    print(f"训练完成!")
    print(f"最佳验证 mAP: {best_map:.4f}")
    print(f"最佳模型: {cfg.OUTPUT_DIR / 'best_model.pth'}")
    print(f"{'='*60}")

    # 保存训练记录
    log = {
        "config": {k: str(v) for k, v in vars(cfg).items() if not k.startswith("_")},
        "train_losses": train_losses,
        "val_metrics": val_metrics,
        "best_map": best_map,
    }
    with open(cfg.OUTPUT_DIR / "training_log.json", "w") as f:
        json.dump(log, f, indent=2, ensure_ascii=False)
    print("训练记录已保存到 training_log.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Faster R-CNN + RSP 遥感目标检测训练")
    parser.add_argument("--resume", type=str, default=None,
                        help="从检查点恢复训练，传 checkpoint_epochX.pth 路径")
    args = parser.parse_args()
    main(resume_path=args.resume)
