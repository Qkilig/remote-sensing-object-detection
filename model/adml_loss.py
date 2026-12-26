"""
自适应调制损失 (Adaptive Modulation Loss — ADML)

公式：
  L_ADML = r(β) · R · L_IoU

原理（源于 ACLNet 的样本处理策略）：
  ① r(β) — 基于 IoU 指数移动平均的动态样本难度调制
     βₜ = α · βₜ₋₁ + (1-α) · mean(IoU)
     r(β) = (1 - β)ᵞ
     训练早期 IoU 普通偏低 → β 小 → r(β) ≈ 1（正常权重）
     训练后期易样本 IoU 高 → β 大 → r(β) 小（降权），难样本仍保持高权重

  ② R — 小目标中心偏移惩罚项
     R = 1 + λ · (dx² + dy²) · exp(-w·h / σ²)
     小目标（w·h 小）→ exp(-w·h/σ²) 大 → 中心偏移惩罚高
     大目标（w·h 大）→ exp(-w·h/σ²) 趋近 0 → 不影响

  ③ L_IoU — 基础 IoU 损失 = 1 - IoU（标准 IoU，非 CIoU）

集成方式：
  from model.adml_loss import patch_adml_loss
  model = YOLO("yolo11n.pt")
  patch_adml_loss(model)          # ← 在 train() 之前调用
  model.train(...)
"""

import torch
import torch.nn as nn


def adml_loss(
    pred_bboxes: torch.Tensor,
    target_bboxes: torch.Tensor,
    ema_iou: torch.Tensor,
    alpha: float = 0.9,
    gamma: float = 2.0,
    lam: float = 0.5,
    size_scale: float = 1.0,
    eps: float = 1e-7,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Adaptive Modulation Loss 核心计算。

    Args:
        pred_bboxes: (N, 4) 预测框，xyxy 格式
        target_bboxes: (N, 4) 真值框，xyxy 格式
        ema_iou: 标量 Tensor，当前 EMA IoU 值
        alpha: EMA 衰减系数（默认 0.9）
        gamma: 调制强度（默认 2.0）
        lam: 中心偏移惩罚权重（默认 0.5）
        size_scale: 目标尺寸归一化尺度（默认 1.0）
        eps: 防止除零

    Returns:
        loss_adml: ADML 损失值
        r_beta: 调制因子
        R: 惩罚因子
    """
    from ultralytics.utils.metrics import bbox_iou

    # === 1. 基础 IoU（标准 IoU，非 CIoU）===
    iou = bbox_iou(pred_bboxes, target_bboxes, xywh=False, CIoU=False)

    # === 2. EMA 调制 r(β) ===
    # βₜ = α · βₜ₋₁ + (1-α) · mean(IoU)
    batch_mean_iou = iou.detach().mean()
    beta = alpha * ema_iou + (1 - alpha) * batch_mean_iou
    r_beta = (1 - beta.detach()) ** gamma   # 不反传梯度到 EMA

    # === 3. 小目标中心偏移惩罚 R ===
    # 提取中心坐标
    x1, y1, x2, y2 = pred_bboxes.chunk(4, -1)
    x1g, y1g, x2g, y2g = target_bboxes.chunk(4, -1)

    pred_cx = (x1 + x2) / 2
    pred_cy = (y1 + y2) / 2
    target_cx = (x1g + x2g) / 2
    target_cy = (y1g + y2g) / 2

    # 中心偏移平方距离
    center_offset = (pred_cx - target_cx).pow(2) + (pred_cy - target_cy).pow(2)

    # 目标尺寸权重（小目标 → 高权重）
    target_w = (x2g - x1g).clamp(min=eps)
    target_h = (y2g - y1g).clamp(min=eps)
    target_area = target_w * target_h
    size_weight = torch.exp(-target_area / size_scale)

    R = 1 + lam * center_offset.detach() * size_weight.detach()

    # === 4. 最终 ADML 损失 ===
    loss_adml = (1.0 - iou) * r_beta * R

    return loss_adml, r_beta, beta


class ADMLBboxLoss(nn.Module):
    """
    自适应调制 Bbox Loss（支持 ADML / CIoU / NWD 三种模式）。

    接口与 ultralytics.utils.loss.BboxLoss 完全兼容。
    支持 loss_type='adml' | 'ciou' | 'nwd'，方便在同一框架下对比。
    """

    def __init__(
        self,
        reg_max: int = 16,
        loss_type: str = 'adml',
        nwd_C: float = 12.8,
        adml_alpha: float = 0.9,
        adml_gamma: float = 2.0,
        adml_lambda: float = 0.5,
        adml_size_scale: float = 1.0,
    ):
        super().__init__()
        from ultralytics.utils.loss import DFLoss

        self.dfl_loss = DFLoss(reg_max) if reg_max > 1 else None
        self.loss_type = loss_type       # 'adml', 'ciou', 'nwd'
        self.nwd_C = nwd_C
        self.adml_alpha = adml_alpha
        self.adml_gamma = adml_gamma
        self.adml_lambda = adml_lambda
        self.adml_size_scale = adml_size_scale

        # ADML: 全局 EMA IoU 追踪（跨 batch 持续更新）
        self.register_buffer('_adml_ema_iou', torch.zeros(1))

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
        """Compute bounding box regression loss."""
        weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1)

        if self.loss_type == 'nwd':
            # === NWD ===
            from model.custom_loss import wasserstein_loss
            iou = wasserstein_loss(
                pred_bboxes[fg_mask],
                target_bboxes[fg_mask],
                C=self.nwd_C,
            )
            loss_iou = ((1.0 - iou) * weight).sum() / target_scores_sum

        elif self.loss_type == 'adml':
            # === ADML ===
            from ultralytics.utils.metrics import bbox_iou

            # 标准 IoU 作为基础
            iou = bbox_iou(pred_bboxes[fg_mask], target_bboxes[fg_mask], xywh=False, CIoU=False)

            # EMA 更新
            batch_mean = iou.detach().mean()
            self._adml_ema_iou = (
                self.adml_alpha * self._adml_ema_iou
                + (1 - self.adml_alpha) * batch_mean
            )

            # r(β) 调制
            r_beta = (1 - self._adml_ema_iou.detach()) ** self.adml_gamma

            # R: 中心偏移 × 尺寸权重
            pred_fg = pred_bboxes[fg_mask]
            target_fg = target_bboxes[fg_mask]

            pred_cx = (pred_fg[:, 0] + pred_fg[:, 2]) / 2
            pred_cy = (pred_fg[:, 1] + pred_fg[:, 3]) / 2
            target_cx = (target_fg[:, 0] + target_fg[:, 2]) / 2
            target_cy = (target_fg[:, 1] + target_fg[:, 3]) / 2

            center_offset = (pred_cx - target_cx).pow(2) + (pred_cy - target_cy).pow(2)

            target_area = ((target_fg[:, 2] - target_fg[:, 0])
                           * (target_fg[:, 3] - target_fg[:, 1])).clamp(min=1e-7)
            size_weight = torch.exp(-target_area / self.adml_size_scale)

            R = 1 + self.adml_lambda * center_offset.detach() * size_weight.detach()

            # 最终 ADML 损失
            loss_iou = ((1.0 - iou) * r_beta * R * weight).sum() / target_scores_sum

        else:
            # === 原始 CIoU ===
            from ultralytics.utils.metrics import bbox_iou

            iou = bbox_iou(pred_bboxes[fg_mask], target_bboxes[fg_mask], xywh=False, CIoU=True)
            loss_iou = ((1.0 - iou) * weight).sum() / target_scores_sum

        # DFL loss (保持不变)
        if self.dfl_loss is not None:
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


class ADMLV8DetectionLoss:  # noqa: N801
    """
    自适应调制 v8DetectionLoss（模块级，可 pickle）。

    将 BboxLoss 替换为 ADMLBboxLoss，支持 ADML / CIoU / NWD 三种模式。
    所有属性在 __init__ 中完成，避免 __getattr__ / deepcopy 问题。
    """

    _loss_type: str = 'adml'
    _nwd_C: float = 12.8
    _adml_alpha: float = 0.9
    _adml_gamma: float = 2.0
    _adml_lambda: float = 0.5
    _adml_size_scale: float = 1.0

    def __init__(self, model, tal_topk=10):
        from ultralytics.utils.loss import v8DetectionLoss

        inner = v8DetectionLoss(model, tal_topk)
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

        # 替换为 ADMLBboxLoss
        device = next(model.parameters()).device
        self.bbox_loss = ADMLBboxLoss(
            reg_max=model.model[-1].reg_max,
            loss_type=self._loss_type,
            nwd_C=self._nwd_C,
            adml_alpha=self._adml_alpha,
            adml_gamma=self._adml_gamma,
            adml_lambda=self._adml_lambda,
            adml_size_scale=self._adml_size_scale,
        ).to(device)

    def __call__(self, preds, batch):
        return self._call_inner(preds, batch)

    def _call_inner(self, preds, batch):
        """直接调用原始损失计算逻辑（使用 self 上已替换的 bbox_loss）。"""
        loss = torch.zeros(3, device=self.device)
        feats = preds[1] if isinstance(preds, tuple) else preds
        pred_distri, pred_scores = torch.cat(
            [xi.view(feats[0].shape[0], self.no, -1) for xi in feats], 2
        ).split((self.reg_max * 4, self.nc), 1)

        pred_scores = pred_scores.permute(0, 2, 1).contiguous()
        pred_distri = pred_distri.permute(0, 2, 1).contiguous()

        dtype = pred_scores.dtype
        batch_size = pred_scores.shape[0]
        imgsz = (
            torch.tensor(feats[0].shape[2:], device=self.device, dtype=dtype)
            * self.stride[0]
        )
        anchor_points, stride_tensor = self.make_anchors(feats, self.stride, 0.5)

        # Targets
        targets = torch.cat(
            (batch["batch_idx"].view(-1, 1), batch["cls"].view(-1, 1), batch["bboxes"]), 1
        )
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


# ─────────────────────────────────────────────
# 全局配置 & Patch 函数
# ─────────────────────────────────────────────

def _configure_adml(
    loss_type: str = 'adml',
    nwd_C: float = 12.8,
    adml_alpha: float = 0.9,
    adml_gamma: float = 2.0,
    adml_lambda: float = 0.5,
    adml_size_scale: float = 1.0,
):
    """配置 ADML 全局参数（模块级，确保可 pickle）。"""
    ADMLV8DetectionLoss._loss_type = loss_type
    ADMLV8DetectionLoss._nwd_C = nwd_C
    ADMLV8DetectionLoss._adml_alpha = adml_alpha
    ADMLV8DetectionLoss._adml_gamma = adml_gamma
    ADMLV8DetectionLoss._adml_lambda = adml_lambda
    ADMLV8DetectionLoss._adml_size_scale = adml_size_scale


def _adml_init_criterion(self):
    """替换 DetectionModel.init_criterion 的全局函数（模块级，确保可 pickle）。"""
    return ADMLV8DetectionLoss(self)


def patch_adml_loss(
    model,
    loss_type: str = 'adml',
    nwd_C: float = 12.8,
    adml_alpha: float = 0.9,
    adml_gamma: float = 2.0,
    adml_lambda: float = 0.5,
    adml_size_scale: float = 1.0,
):
    """
    替换 YOLO 模型的检测损失为 ADML（自适应调制损失）。

    必须在 model.train() 之前调用。

    Args:
        model: YOLO 模型实例（YOLO("yolo11n.pt") 加载后即可调用）
        loss_type: 损失类型，'adml' | 'ciou' | 'nwd'
        nwd_C: NWD 归一化常数（仅 loss_type='nwd' 时生效）
        adml_alpha: EMA 衰减系数
        adml_gamma: 调制强度
        adml_lambda: 中心偏移惩罚权重
        adml_size_scale: 目标尺寸归一化尺度
    """
    from ultralytics.nn.tasks import DetectionModel

    # 配置全局参数
    _configure_adml(
        loss_type=loss_type,
        nwd_C=nwd_C,
        adml_alpha=adml_alpha,
        adml_gamma=adml_gamma,
        adml_lambda=adml_lambda,
        adml_size_scale=adml_size_scale,
    )

    # 类级别替换（训练器内部新建 DetectionModel 时自动生效）
    DetectionModel.init_criterion = _adml_init_criterion

    # 当前模型实例也一并设置
    if model is not None and hasattr(model, "model") and isinstance(model.model, DetectionModel):
        model.model.criterion = ADMLV8DetectionLoss(model.model)

    print(f"[ADML Patch] DetectionModel.init_criterion 已替换为 {loss_type.upper()}"
          + (f" (α={adml_alpha}, γ={adml_gamma}, λ={adml_lambda}, σ={adml_size_scale})"
             if loss_type == 'adml' else ""))
