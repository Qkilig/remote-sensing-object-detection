"""
加权双向特征金字塔 BiFPN（改进 #3）

原理（源于 EfficientDet — 加权双向特征融合）：
  YOLO11 默认 PAN-FPN 使用简单 Concat 进行特征融合，
  BiFPN 引入可学习的跨尺度特征权重，动态分配各层贡献度：
    - 浅层（P3）特征通道权重更高 → 小目标细节不易丢失
    - 深层（P5）语义信息通过双向路径充分传递到浅层
    - fast normalized fusion: O = relu(w₁)I₁ + relu(w₂)I₂ / (ε + Σrelu(w))

  对比赛意义：10,000×10,000 大图上小舰船/车辆的特征传递更充分

通道架构（YOLO11n 适配）：
  Encoder:  P3(128)  P4(128)  P5(256)
                ↓        ↓        ↓
  Projection: 128      128      128  (Conv1×1)
                ↓        ↓        ↓
                P3_td ←─ P4_td ←── P5_td  ← top-down
                  ↓         ↓         ↓
                P3_bu ──→ P4_bu ──→ P5_bu  → bottom-up
                 ↓         ↓         ↓
  Output:    Conv64    Identity  Conv256
                 ↓         ↓         ↓
              P3(64)   P4(128)   P5(256)  ← Detect input

集成方式：
  from model.bifpn_neck import patch_bifpn
  model = YOLO("yolo11n.pt")
  patch_bifpn(model)          # ← 在 train() 之前调用
  model.train(...)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import types

from ultralytics.nn.modules import Conv, Detect


class FusionNode(nn.Module):
    """
    单个 BiFPN 加权融合节点：

    out = Conv₃ₓ₃( relu(w₁)·I₁ / Σw  +  relu(w₂)·I₂ / Σw )

    内置通道投影，输入输出通道可不同。
    """

    def __init__(self, ch_in1: int, ch_in2: int, ch_out: int, eps: float = 1e-4):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(2))

        self.proj1 = Conv(ch_in1, ch_out, 1) if ch_in1 != ch_out else nn.Identity()
        self.proj2 = Conv(ch_in2, ch_out, 1) if ch_in2 != ch_out else nn.Identity()
        self.conv = Conv(ch_out, ch_out, 3)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        x1 = self.proj1(x1)
        x2 = self.proj2(x2)
        w = F.relu(self.weight)
        w = w / (w.sum() + self.eps)
        return self.conv(w[0] * x1 + w[1] * x2)


class BiFPN(nn.Module):
    """
    加权双向特征金字塔（YOLO11n 适配版）

    输入：P3(128ch), P4(128ch), P5(256ch)  ← backbone output
    输出：P3(64ch),  P4(128ch), P5(256ch)  ← Detect 输入
    """

    def __init__(self, num_repeats: int = 2, eps: float = 1e-4):
        super().__init__()
        self.num_repeats = num_repeats

        # ====== 输入端投影到统一通道 (128) ======
        # P5 从 256→128，P3/P4 保持 128
        self.p5_proj = Conv(256, 128, 1)

        # ====== 4 个融合节点（全部在 128ch 空间操作） ======
        # P4_td = Fusion(P4(128), Upsample(P5_proj(128))) → 128
        self.td4 = FusionNode(128, 128, 128, eps)
        # P3_td = Fusion(P3(128), Upsample(P4_td(128))) → 128
        self.td3 = FusionNode(128, 128, 128, eps)
        # P4_bu = Fusion(P4_td(128), Downsample(P3_td(128))) → 128
        self.bu4 = FusionNode(128, 128, 128, eps)
        # P5_bu = Fusion(P5_proj(128), Downsample(P4_bu(128))) → 128
        self.bu5 = FusionNode(128, 128, 128, eps)

        # ====== 输出端投影回 Detect 所需通道 ======
        # P3_out: 128→64,  P4_out: 保持128,  P5_out: 128→256
        self.p3_out_proj = Conv(128, 64, 1)
        self.p5_out_proj = Conv(128, 256, 1)

    def forward(self, features):
        """
        Args:
            features: [P3(128ch, H/8), P4(128ch, H/16), P5(256ch, H/32)]

        Returns:
            [P3_out(64ch, H/8), P4_out(128ch, H/16), P5_out(256ch, H/32)]
        """
        p3, p4, p5 = features

        # 投影到统一通道
        p5 = self.p5_proj(p5)  # 256→128

        for _ in range(self.num_repeats):
            # === Top-down ===
            p5_up = F.interpolate(p5, size=p4.shape[2:], mode='nearest')
            p4_td = self.td4(p4, p5_up)

            p4_up = F.interpolate(p4_td, size=p3.shape[2:], mode='nearest')
            p3_td = self.td3(p3, p4_up)

            # === Bottom-up ===
            p3_down = F.interpolate(p3_td, size=p4_td.shape[2:], mode='nearest')
            p4_bu = self.bu4(p4_td, p3_down)

            p4_down = F.interpolate(p4_bu, size=p5.shape[2:], mode='nearest')
            p5_bu = self.bu5(p5, p4_down)

            p3, p4, p5 = p3_td, p4_bu, p5_bu

        # 输出投影到 Detect 所需通道
        return [self.p3_out_proj(p3), p4, self.p5_out_proj(p5)]


# ─────────────────────────────────────────────
# Patch 函数
# ─────────────────────────────────────────────

def _build_bifpn_predict_once(bifpn: BiFPN):
    """
    构建 _predict_once 替换函数。

    流程：
      1. 正常执行 backbone（层 0-10），保存 P3(4)、P4(6)、P5(10)
      2. 跳过 neck 层（11-22，即原始 PAN-FPN）
      3. 用 BiFPN 融合三尺度特征
      4. 送入 Detect（最末层）
    """

    def _bifpn_predict_once(self, x, profile=False, visualize=False, embed=False):
        n_layers = len(self.model)
        detect_idx = n_layers - 1
        # ── YOLO11n 固定索引 ──
        BACKBONE_END = 10
        P3, P4, P5 = 4, 6, 10

        y = [None] * n_layers
        dt = []

        for m in self.model:
            idx = m.i

            # 跳过 neck 层 (11-22)
            if BACKBONE_END < idx < detect_idx:
                continue

            # Detect 层：BiFPN 融合 backbone 特征后送入
            if idx == detect_idx:
                p3, p4, p5 = y[P3], y[P4], y[P5]
                x = m(bifpn([p3, p4, p5]))
                y[idx] = x if idx in self.save else None
                continue

            # 正常 backbone 前向
            if m.f != -1:
                if isinstance(m.f, int):
                    x = y[m.f]
                else:
                    x = [x if j == -1 else y[j] for j in m.f]

            x = m(x)
            y[idx] = x if idx in self.save else None

        return x

    return _bifpn_predict_once


def patch_bifpn(yolo_model, num_repeats: int = 2):
    """
    将 YOLO 模型的 PAN-FPN 替换为 BiFPN（加权双向特征金字塔）。

    通过重写 _predict_once 跳过 PAN-FPN neck 层，插入 BiFPN 融合。
    支持训练和推理模式。

    Args:
        yolo_model: YOLO 实例（如 YOLO("yolo11n.pt") 之后）
        num_repeats: BiFPN top-down+bottom-up 循环次数（默认 2）
    """
    model = yolo_model.model  # BaseModel

    assert isinstance(model.model[-1], Detect), \
        "模型最后一层不是 Detect，不支持的模型架构"

    bifpn = BiFPN(num_repeats=num_repeats).to(next(model.parameters()).device)
    model.bifpn = bifpn

    # 备份并替换
    model._orig_predict_once = model._predict_once
    model._predict_once = types.MethodType(
        _build_bifpn_predict_once(bifpn), model
    )

    n_params = sum(p.numel() for p in bifpn.parameters())
    print(f"[BiFPN Patch] PAN-FPN → BiFPN (num_repeats={num_repeats}, "
          f"params={n_params})")


def restore_bifpn(yolo_model):
    """恢复原始 _predict_once，撤销 patch_bifpn。"""
    model = yolo_model.model
    if hasattr(model, '_orig_predict_once'):
        model._predict_once = model._orig_predict_once
        del model._orig_predict_once
    if hasattr(model, 'bifpn'):
        del model.bifpn
    print("[BiFPN Restore] OK")
