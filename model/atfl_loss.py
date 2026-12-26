"""
ATFL (Adaptive Threshold Focal Loss) — 替换分类损失 (cls loss)

原理：
  YOLO 原始分类损失使用 BCEWithLogitsLoss，对所有样本等权处理。
  ATFL 借鉴 Focal Loss 思想，但引入自适应机制：

  ① 正样本自适应聚焦
     γ_at = γ_base · (1 - p̂ₑₘₐ)
     p̂ₑₘₐ 是正样本预测概率的指数移动平均
     训练早期 p̂ₑₘₐ 低 → γ_at 大 → 对难样本施加强调制
     训练后期 p̂ₑₘₐ 高 → γ_at 小 → 减少过度惩罚，保留易样本贡献

  ② 负样本标准 Focal 压制
     对背景样本使用 (1-α) · p^γ 权重压制的标准 Focal Loss

  ③ 适用于遥感目标检测的类别不均衡场景
     α 平衡正负样本，γ 根据模型学习状态动态调整

集成方式：
  from model.atfl_loss import patch_atfl_loss
  model = YOLO("yolo11n.pt")
  patch_atfl_loss(model)          # ← 在 train() 之前调用
  model.train(...)
"""

import torch
import torch.nn as nn


class ATFLoss(nn.Module):
    """
    Adaptive Threshold Focal Loss.

    接口与 BCEWithLogitsLoss(reduction='none') 兼容：
    - 接收原始 logits（pre-sigmoid）
    - 内部应用 sigmoid 后按正/负样本分别计算
    - 返回逐元素损失（与输入同形状）

    Args:
        gamma: Focal Loss 基础聚焦参数（默认 2.0）
        alpha: 正样本平衡权重（默认 0.25）
        ema_decay: 正样本概率 EMA 衰减系数（默认 0.999）
        eps: 防止 log(0)
    """

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: float = 0.25,
        ema_decay: float = 0.999,
        eps: float = 1e-7,
    ):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.ema_decay = ema_decay
        self.eps = eps

        # EMA tracker：跨 batch 追踪正样本平均预测概率
        self.register_buffer('_pos_ema', None)

    @torch.no_grad()
    def _update_ema(self, pos_probs: torch.Tensor):
        """更新正样本预测概率的 EMA。"""
        if pos_probs.numel() == 0:
            return
        batch_mean = pos_probs.mean()
        if self._pos_ema is None:
            self._pos_ema = torch.full_like(batch_mean, 0.5)
        self._pos_ema.mul_(self.ema_decay).add_(batch_mean * (1 - self.ema_decay))

    def forward(
        self,
        pred_logits: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            pred_logits: (..., nc) 原始分类 logits
            target: (..., nc) 目标标签（one-hot 或软标签）

        Returns:
            逐元素损失，形状与 pred_logits 相同
        """
        prob = pred_logits.sigmoid()                     # (..., nc)
        pos_mask = target > 0                            # 正样本标记

        loss = torch.zeros_like(prob)

        # ── 正样本：自适应聚焦 ──
        if pos_mask.any():
            pos_prob = prob[pos_mask]

            # 更新 EMA
            self._update_ema(pos_prob.detach())

            # 自适应聚焦参数：γ_at = γ · (1 - p̂ₑₘₐ)
            pos_ema = (self._pos_ema.detach()
                       if self._pos_ema is not None
                       else torch.tensor(0.5, device=prob.device))
            gamma_at = torch.clamp(self.gamma * (1.0 - pos_ema), min=0.5)

            # Focal Loss 形式：-α · (1-p)ᵞᵃᵗ · log(p)
            pos_loss = -self.alpha * (1.0 - pos_prob).pow(gamma_at) \
                       * torch.log(pos_prob.clamp(min=self.eps))
            loss[pos_mask] = pos_loss.to(dtype=loss.dtype)

        # ── 负样本：标准 Focal 压制 ──
        neg_mask = ~pos_mask
        if neg_mask.any():
            neg_prob = prob[neg_mask]
            # -(1-α) · pᵞ · log(1-p)
            neg_loss = -(1.0 - self.alpha) * neg_prob.pow(self.gamma) \
                       * torch.log((1.0 - neg_prob).clamp(min=self.eps))
            loss[neg_mask] = neg_loss.to(dtype=loss.dtype)

        return loss


class ATFLV8DetectionLoss:  # noqa: N801
    """
    将 cls loss 替换为 ATFL 的 v8DetectionLoss。

    模块级顶层类，所有属性在 __init__ 中完成，确保可 pickle。
    与 ADMLV8DetectionLoss、CustomV8DetectionLoss 模式一致。
    """

    _atfl_gamma: float = 2.0
    _atfl_alpha: float = 0.25
    _atfl_ema_decay: float = 0.999

    def __init__(self, model, tal_topk=10):
        from ultralytics.utils.loss import v8DetectionLoss

        inner = v8DetectionLoss(model, tal_topk)
        self.proj = inner.proj
        self.hyp = inner.hyp
        self.stride = inner.stride
        self.nc = inner.nc
        self.no = inner.no
        self.reg_max = inner.reg_max
        self.device = inner.device
        self.use_dfl = inner.use_dfl
        self.assigner = inner.assigner

        # 保存 bbox_loss 和原始 BCE（其实 bbox_loss 不动，只替换 cls loss）
        self.bbox_loss = inner.bbox_loss

        # 替换分类损失为 ATFL
        self.bce = ATFLoss(
            gamma=self._atfl_gamma,
            alpha=self._atfl_alpha,
            ema_decay=self._atfl_ema_decay,
        )

    def __call__(self, preds, batch):
        return self._call_inner(preds, batch)

    def _call_inner(self, preds, batch):
        """直接从 v8DetectionLoss 复制，仅修改 loss[1] 计算方式。"""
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

        # ── Cls loss (ATFL 替换 BCE) ──
        loss[1] = self.bce(pred_scores, target_scores.to(dtype)).sum() / target_scores_sum

        # ── Bbox loss (保持不变) ──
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

def _configure_atfl(
    gamma: float = 2.0,
    alpha: float = 0.25,
    ema_decay: float = 0.999,
):
    """配置 ATFL 全局参数（模块级，确保可 pickle）。"""
    ATFLV8DetectionLoss._atfl_gamma = gamma
    ATFLV8DetectionLoss._atfl_alpha = alpha
    ATFLV8DetectionLoss._atfl_ema_decay = ema_decay


def _atfl_init_criterion(self):
    """替换 DetectionModel.init_criterion 的全局函数（模块级，确保可 pickle）。"""
    return ATFLV8DetectionLoss(self)


def patch_atfl_loss(
    model,
    gamma: float = 2.0,
    alpha: float = 0.25,
    ema_decay: float = 0.999,
):
    """
    替换 YOLO 模型的分类损失为 ATFL（Adaptive Threshold Focal Loss）。

    必须在 model.train() 之前调用。

    Args:
        model: YOLO 模型实例（YOLO("yolo11n.pt") 加载后即可调用）
        gamma: Focal Loss 基础聚焦参数
        alpha: 正样本平衡权重
        ema_decay: 正样本概率 EMA 衰减系数
    """
    from ultralytics.nn.tasks import DetectionModel

    # 配置全局参数
    _configure_atfl(gamma=gamma, alpha=alpha, ema_decay=ema_decay)

    # 类级别替换（训练器内部新建 DetectionModel 时自动生效）
    DetectionModel.init_criterion = _atfl_init_criterion

    # 当前模型实例也一并设置
    if model is not None and hasattr(model, "model") and isinstance(model.model, DetectionModel):
        model.model.criterion = ATFLV8DetectionLoss(model.model)

    print(f"[ATFL Patch] cls loss 已替换为 ATFL (γ={gamma}, α={alpha}, ema_decay={ema_decay})")
