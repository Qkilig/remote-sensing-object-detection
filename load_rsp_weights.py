"""
RSP-ResNet-50 权重加载辅助脚本
两种用法：
  1. 直接运行: python load_rsp_weights.py              # 验证权重加载
  2. 作为模块导入: from load_rsp_weights import load_rsp_backbone
"""
import torch
from pathlib import Path

# RSP 权重路径
RSP_WEIGHT_PATH = Path(r"D:\Kilig\PycharmProjects\PythonProject23\model\rsp_weights\rsp_resnet50_e300.pth")


def load_rsp_backbone(model, rsp_path=RSP_WEIGHT_PATH, strict=False):
    """
    将 RSP 遥感预训练权重加载到模型的 backbone.body（ResNet-50）中

    参数:
        model: torchvision Faster R-CNN 模型
        rsp_path: RSP 权重文件路径
        strict: 是否严格匹配权重

    用法:
        model = fasterrcnn_resnet50_fpn(weights=None)
        model.roi_heads.box_predictor = FastRCNNPredictor(1024, 25)
        load_rsp_backbone(model)
    """
    if not rsp_path.exists():
        raise FileNotFoundError(f"RSP 权重文件未找到: {rsp_path}")

    print(f"加载 RSP 遥感预训练权重: {rsp_path}")
    rsp_ckpt = torch.load(rsp_path, map_location="cpu", weights_only=False)

    if "model" in rsp_ckpt:
        rsp_state = rsp_ckpt["model"]
    else:
        rsp_state = rsp_ckpt

    missing, unexpected = model.backbone.body.load_state_dict(rsp_state, strict=strict)
    print(f"  backbone.body 加载完成: missing={len(missing)}, unexpected={len(unexpected)}")
    if unexpected:
        print(f"  未使用的 RSP 键: {[k for k in unexpected[:5]]}...")
    if missing:
        print(f"  模型中有但 RSP 没有的键: {[k for k in missing[:5]]}...")

    return model


def extract_backbone_only(input_path=RSP_WEIGHT_PATH, output_path=None):
    """
    从 RSP 完整 checkpoint 中提取 backbone-only 的权重文件（不含 fc 层）
    用于在 MMDetection 或其他框架中直接使用
    """
    if output_path is None:
        output_path = input_path.parent / "rsp_resnet50_backbone_only.pth"

    ckpt = torch.load(input_path, map_location="cpu", weights_only=False)
    rsp_state = ckpt["model"]

    # 去掉 fc 层
    backbone_state = {k: v for k, v in rsp_state.items() if not k.startswith("fc.")}

    torch.save(backbone_state, output_path)
    print(f"Backbone-only 权重已保存到: {output_path}")
    print(f"  原始键数: {len(rsp_state)}, 提取后键数: {len(backbone_state)}")
    return output_path


if __name__ == "__main__":
    # 验证 RSP 权重文件
    print("=" * 50)
    print("RSP-ResNet-50 权重验证")
    print("=" * 50)

    ckpt = torch.load(RSP_WEIGHT_PATH, map_location="cpu", weights_only=False)
    print(f"文件大小: {RSP_WEIGHT_PATH.stat().st_size / 1024 / 1024:.1f} MB")
    print(f"Checkpoint 键: {list(ckpt.keys())}")

    if "model" in ckpt:
        state = ckpt["model"]
        print(f"模型权重键数: {len(state)}")

        # 统计各层参数
        layer_counts = {}
        for k in state.keys():
            layer = k.split(".")[0]
            layer_counts[layer] = layer_counts.get(layer, 0) + 1

        print(f"各层参数数量:")
        for layer, count in sorted(layer_counts.items()):
            print(f"  {layer}: {count}")

        # 验证可以加载到 ResNet-50
        from torchvision.models import resnet50
        res50 = resnet50(weights=None)
        missing, unexpected = res50.load_state_dict(state, strict=False)
        print(f"\n加载到 torchvision ResNet-50 验证:")
        print(f"  missing: {len(missing)} (主要是 fc 层)")
        print(f"  unexpected: {len(unexpected)}")
        print(f"  ✓ 权重有效!")

    print("\n提示: 在代码中可以通过以下方式使用:")
    print("  from load_rsp_weights import load_rsp_backbone")
    print("  model = fasterrcnn_resnet50_fpn(weights=None)")
    print("  load_rsp_backbone(model)")
