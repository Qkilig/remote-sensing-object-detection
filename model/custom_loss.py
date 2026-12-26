"""
自定义 YOLO 损失函数 — Hybrid NWD + CIoU（尺度自适应混合）

NWD 原理：
  将边界框建模为二维高斯分布 N(μ, Σ)，其中 μ=(cx, cy)，Σ=diag(w²/4, h²/4)
  W₂² = ||μ₁-μ₂||²₂ + ||Σ₁^(1/2)-Σ₂^(1/2)||²_F
      = (cx₁-cx₂)² + (cy₁-cy₂)² + (w₁-w₂)²/4 + (h₁-h₂)²/4
  NWD  = exp(-√(W₂²) / C)

  相比 CIoU，NWD 对小目标的位置偏差更不敏感，适合遥感小目标场景。

混合策略（Hybrid）——解决纯 NWD 不如 CIoU 的问题：
  纯 NWD 丢失了 CIoU 的宽高比和中心距离几何约束，对中大目标不利。
  Hybrid 模式按目标尺寸自适应加权：
    L = α(area) · L_NWD + (1-α(area)) · L_CIoU
    α(area) = α_min + (1-α_min) · exp(-area / scale)
    小目标 area 小 → α≈1 → NWD 主导（梯度好）
    大目标 area 大 → α≈α_min → CIoU 主导（几何约束强）

集成方式：
  from model.custom_loss import patch_yolo_loss
  model = YOLO("yolo11n.pt")
  patch_yolo_loss(model, hybrid=True, nwd_C=12.8)   # ← 在 train() 之前调用
  model.train(...)
"""

import torch
import torch.nn as nn


def wasserstein_loss(
    box1: torch.Tensor,
    box2: torch.Tensor,
    C: float = 12.8,
    eps: float = 1e-7,
) -> torch.Tensor:
    """
    Normalized Wasserstein Distance (NWD).

    Args:
        box1: (..., 4) 预测框，xyxy 格式
        box2: (..., 4) 真值框，xyxy 格式
        C: 归一化常数（≈ 数据集平均目标尺寸），默认 12.8
        eps: 防止除零

    Returns:
        NWD 值，(0, 1]，越接近 1 表示越相似
    """
    x1, y1, x2, y2 = box1.chunk(4, -1)
    x1g, y1g, x2g, y2g = box2.chunk(4, -1)

    # 转为中心格式 (cx, cy, w, h)
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    w = x2 - x1 + eps
    h = y2 - y1 + eps

    cxg = (x1g + x2g) / 2
    cyg = (y1g + y2g) / 2
    wg = x2g - x1g + eps
    hg = y2g - y1g + eps

    # W₂²（对角协方差简化形式）
    w2_sq = (cx - cxg).pow(2) + (cy - cyg).pow(2) + (w - wg).pow(2) / 4 + (h - hg).pow(2) / 4

    # NWD = exp(-√(W₂²) / C)
    nwd = torch.exp(-torch.sqrt(w2_sq.clamp(min=eps)) / C)
    return nwd


class CustomBboxLoss(nn.Module):
    """
    自定义 Bbox Loss，支持三种模式：
      - hybrid (默认): CIoU + NWD 尺度自适应混合
      - nwd: 纯 NWD
      - ciou: 纯 CIoU
    接口与 ultralytics.utils.loss.BboxLoss 完全兼容。
    """

    def __init__(
        self,
        reg_max: int = 16,
        use_nwd: bool = True,
        nwd_C: float = 12.8,
        hybrid: bool = True,
        hybrid_scale: float = 15.0,
        hybrid_alpha_min: float = 0.2,
    ):
        super().__init__()
        from ultralytics.utils.loss import DFLoss

        self.dfl_loss = DFLoss(reg_max) if reg_max > 1 else None
        self.use_nwd = use_nwd
        self.nwd_C = nwd_C
        self.hybrid = hybrid
        self.hybrid_scale = hybrid_scale
        self.hybrid_alpha_min = hybrid_alpha_min

    def forward(
        self,
        pred_dist: torch.Tensor,
        pred_bboxes: torch.Tensor,
        anchor_points: torch.Tensor,
        target_bboxes: torch.Tensor,
        target_scores: torch.Tensor,
        target_scores_sum: torch.Tensor,
        fg_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute bounding box regression loss (Hybrid NWD+CIoU + DFL)."""
        weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1)
        pred_fg = pred_bboxes[fg_mask]
        target_fg = target_bboxes[fg_mask]

        if self.hybrid:
            # === Hybrid: CIoU + NWD 尺度自适应加权 ===
            from ultralytics.utils.metrics import bbox_iou

            # CIoU loss（保留宽高比 + 中心距离约束）
            iou_ciou = bbox_iou(pred_fg, target_fg, xywh=False, CIoU=True)
            loss_ciou = (1.0 - iou_ciou) * weight

            # NWD loss（小目标梯度友好）
            nwd = wasserstein_loss(pred_fg, target_fg, C=self.nwd_C)
            loss_nwd = (1.0 - nwd) * weight

            # 尺度自适应权重：α = α_min + (1-α_min)·exp(-area/scale)
            tw = (target_fg[:, 2] - target_fg[:, 0]).clamp(min=1e-7)
            th = (target_fg[:, 3] - target_fg[:, 1]).clamp(min=1e-7)
            target_area = (tw * th).unsqueeze(-1)
            alpha = self.hybrid_alpha_min + (1.0 - self.hybrid_alpha_min) * \
                    torch.exp(-target_area / self.hybrid_scale)

            loss_iou = (alpha * loss_nwd + (1.0 - alpha) * loss_ciou).sum() / target_scores_sum

        elif self.use_nwd:
            # === 纯 NWD ===
            iou = wasserstein_loss(pred_fg, target_fg, C=self.nwd_C)
            loss_iou = ((1.0 - iou) * weight).sum() / target_scores_sum

        else:
            # === 纯 CIoU ===
            from ultralytics.utils.metrics import bbox_iou
            iou = bbox_iou(pred_fg, target_fg, xywh=False, CIoU=True)
            loss_iou = ((1.0 - iou) * weight).sum() / target_scores_sum

        # DFL loss (保持不变)
        if self.dfl_loss:
            from ultralytics.utils.tal import bbox2dist

            target_ltrb = bbox2dist(anchor_points, target_bboxes, self.dfl_loss.reg_max - 1)
            loss_dfl = (
                self.dfl_loss(pred_dist[fg_mask].view(-1, self.dfl_loss.reg_max), target_ltrb[fg_mask])
                * weight
            )
            loss_dfl = loss_dfl.sum() / target_scores_sum
        else:
            loss_dfl = torch.tensor(0.0, device=pred_dist.device)

        return loss_iou, loss_dfl


class CustomV8DetectionLoss:  # noqa: N801
    """
    v8DetectionLoss 的 NWD 替代版本（模块级，可 pickle）。

    直接将 BboxLoss 替换为 CustomBboxLoss（内部使用 NWD 替代 CIoU），
    所有属性都在 __init__ 中完成，避免 __getattr__ 被 deepcopy 误触发。
    """

    _use_nwd: bool = True
    _nwd_C: float = 12.8
    _hybrid: bool = True
    _hybrid_scale: float = 15.0
    _hybrid_alpha_min: float = 0.2

    def __init__(self, model, tal_topk=10):
        from ultralytics.utils.loss import v8DetectionLoss

        # 创建原始 v8DetectionLoss 并直接暴露所有需要的属性
        inner = v8DetectionLoss(model, tal_topk)
        self.bbox_loss = inner.bbox_loss
        self.proj = inner.proj
        self.bce = inner.bce
        self.hyp = inner.hyp
        self.stride = inner.stride
        self.nc = inner.nc
        self.no = inner.no
        self.reg_max = inner.reg_max
        self.device = inner.device
        self.use_dfl = inner.use_dfl
        self.assigner = inner.assigner

        # 替换 bbox_loss 为 Hybrid NWD+CIoU 版本
        device = next(model.parameters()).device
        self.bbox_loss = CustomBboxLoss(
            reg_max=model.model[-1].reg_max,
            use_nwd=self._use_nwd,
            nwd_C=self._nwd_C,
            hybrid=self._hybrid,
            hybrid_scale=self._hybrid_scale,
            hybrid_alpha_min=self._hybrid_alpha_min,
        ).to(device)

    def __call__(self, preds, batch):
        # 转发给原始 v8DetectionLoss 的 __call__
        return self._call_inner(preds, batch)

    def _call_inner(self, preds, batch):
        """直接调用原始损失计算逻辑（引用 self 上已替换的 bbox_loss）。"""
        from ultralytics.utils.loss import v8DetectionLoss

        loss = torch.zeros(3, device=self.device)
        feats = preds[1] if isinstance(preds, tuple) else preds
        pred_distri, pred_scores = torch.cat([xi.view(feats[0].shape[0], self.no, -1) for xi in feats], 2).split(
            (self.reg_max * 4, self.nc), 1
        )

        pred_scores = pred_scores.permute(0, 2, 1).contiguous()
        pred_distri = pred_distri.permute(0, 2, 1).contiguous()

        dtype = pred_scores.dtype
        batch_size = pred_scores.shape[0]
        imgsz = torch.tensor(feats[0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]
        anchor_points, stride_tensor = self.make_anchors(feats, self.stride, 0.5)

        # Targets
        targets = torch.cat((batch["batch_idx"].view(-1, 1), batch["cls"].view(-1, 1), batch["bboxes"]), 1)
        targets = self.preprocess(targets, batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
        gt_labels, gt_bboxes = targets.split((1, 4), 2)
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)

        # Pboxes
        pred_bboxes = self.bbox_decode(anchor_points, pred_distri)

        _, target_bboxes, target_scores, fg_mask, _ = self.assigner(
            pred_scores.detach().sigmoid(),
            (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
        )

        target_scores_sum = max(target_scores.sum(), 1)

        # Cls loss
        loss[1] = self.bce(pred_scores, target_scores.to(dtype)).sum() / target_scores_sum

        # Bbox loss
        if fg_mask.sum():
            loss[0], loss[2] = self.bbox_loss(
                pred_distri,
                pred_bboxes,
                anchor_points,
                target_bboxes / stride_tensor,
                target_scores,
                target_scores_sum,
                fg_mask,
            )

        loss[0] *= self.hyp.box
        loss[1] *= self.hyp.cls
        loss[2] *= self.hyp.dfl

        return loss * batch_size, loss.detach()

    @staticmethod
    def make_anchors(feats, strides, grid_cell_offset=0.5):
        from ultralytics.utils.tal import make_anchors as _make_anchors
        return _make_anchors(feats, strides, grid_cell_offset)

    def preprocess(self, targets, batch_size, scale_tensor):
        from ultralytics.utils.loss import v8DetectionLoss
        return v8DetectionLoss.preprocess(self, targets, batch_size, scale_tensor)

    def bbox_decode(self, anchor_points, pred_dist):
        from ultralytics.utils.loss import v8DetectionLoss
        return v8DetectionLoss.bbox_decode(self, anchor_points, pred_dist)


def _configure_nwd(
    use_nwd: bool = True,
    nwd_C: float = 12.8,
    hybrid: bool = True,
    hybrid_scale: float = 15.0,
    hybrid_alpha_min: float = 0.2,
):
    """配置全局参数（模块级，确保可 pickle）。"""
    CustomV8DetectionLoss._use_nwd = use_nwd
    CustomV8DetectionLoss._nwd_C = nwd_C
    CustomV8DetectionLoss._hybrid = hybrid
    CustomV8DetectionLoss._hybrid_scale = hybrid_scale
    CustomV8DetectionLoss._hybrid_alpha_min = hybrid_alpha_min


def _nwd_init_criterion(self):
    """替换 DetectionModel.init_criterion 的全局函数（模块级，确保可 pickle）。"""
    return CustomV8DetectionLoss(self)


def patch_yolo_loss(
    model,
    use_nwd: bool = True,
    nwd_C: float = 12.8,
    hybrid: bool = True,
    hybrid_scale: float = 15.0,
    hybrid_alpha_min: float = 0.2,
):
    """
    替换 YOLO 模型的检测损失为 Hybrid NWD+CIoU 版本。

    原理：
      YOLO.train() 内部会新建 DetectionModel（见 model.py 第775行），
      因此必须在类级别替换 DetectionModel.init_criterion 方法，
      使所有新建实例自动使用 Hybrid 损失。

      BaseModel.loss() 检查 self.criterion 是否存在，若不存在则调用
      self.init_criterion() 创建损失函数。

    必须在 model.train() 之前调用。

    Args:
        model: YOLO 模型实例
        use_nwd: 是否启用 NWD（hybrid=False 时生效）
        nwd_C: NWD 归一化常数
        hybrid: 是否使用 Hybrid 混合模式（默认 True）
        hybrid_scale: 尺度自适应衰减参数，越小越激进
        hybrid_alpha_min: 大目标的 NWD 最低权重
    """
    from ultralytics.nn.tasks import DetectionModel

    _configure_nwd(
        use_nwd=use_nwd,
        nwd_C=nwd_C,
        hybrid=hybrid,
        hybrid_scale=hybrid_scale,
        hybrid_alpha_min=hybrid_alpha_min,
    )

    # === 类级别替换 ===
    DetectionModel.init_criterion = _nwd_init_criterion

    # === 当前模型实例也一并设置 ===
    if model is not None and hasattr(model, "model") and isinstance(model.model, DetectionModel):
        model.model.criterion = CustomV8DetectionLoss(model.model)

    mode = "Hybrid NWD+CIoU" if hybrid else ("NWD" if use_nwd else "CIoU")
    print(f"[Loss Patch] DetectionModel.init_criterion 已替换为 {mode} (C={nwd_C}"
          + (f", scale={hybrid_scale}, α_min={hybrid_alpha_min})" if hybrid else ")"))
