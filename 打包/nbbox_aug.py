# -*- coding: utf-8 -*-
"""
NBBOX (Noisy Bounding Box) 数据增强 — 移植自 https://github.com/unique-chan/NBBOX
(Noisy Bounding Box Improves Remote Sensing Object Detection, IEEE GRSL 2025)

本实现针对 YOLO 水平边界框 (HBB) 与 ultralytics 管线适配:
- 原始论文对 OBB 的 angle 旋转, 此处对 HBB 取旋转后的轴对齐外接矩形 (AABB) 近似
- 训练时对每个 GT 框施加独立随机噪声:
    scale:     宽/高随机缩放 scale_range 内 (每个框独立; isotropically_rescaled=True 时等比)
    angle:     绕中心旋转 angle_range 内 (每个框独立; 小目标跳过)
    translate: 中心平移 translate_range 像素 (每个框独立; isotropically_translated=True 时 xy 同量)
    threshold: 宽或高 < threshold 像素的框不做任何变换 (论文默认 16px, 保护小目标)
"""
import numpy as np

__all__ = ["NoisyBBox", "NoisyYOLODataset", "patch_yolodataset"]


class NoisyBBox:
    def __init__(self, scale_range=(0.7, 1.0), isotropically_rescaled=True,
                 angle_range=(-2, 2), translate_range=(-2, 2),
                 isotropically_translated=False, threshold=16.0):
        self.scale_range = scale_range
        self.isotropically_rescaled = isotropically_rescaled
        self.angle_range = angle_range
        self.translate_range = translate_range
        self.isotropically_translated = isotropically_translated
        self.threshold = threshold

    def __repr__(self):
        return (f"NoisyBBox(scale={self.scale_range}, iso_scale={self.isotropically_rescaled}, "
                f"angle={self.angle_range}, translate={self.translate_range}, "
                f"iso_trans={self.isotropically_translated}, threshold={self.threshold})")

    def apply(self, bboxes, ori_shape):
        """对 (N,4) xywhn 归一化框施加噪声, 原地修改并返回。
        bboxes:  np.ndarray (N,4) [cx, cy, w, h] (归一化)
        ori_shape: (h, w) 原图像素尺寸
        """
        if bboxes is None or len(bboxes) == 0:
            return bboxes
        bboxes = np.asarray(bboxes, dtype=np.float64)
        n = bboxes.shape[0]
        h, w = ori_shape[:2]
        if h == 0 or w == 0:
            return bboxes

        pw = bboxes[:, 2] * w   # 像素宽
        ph = bboxes[:, 3] * h   # 像素高
        small = (pw < self.threshold) | (ph < self.threshold)

        # 1) 缩放
        if self.isotropically_rescaled:
            scales = np.random.uniform(self.scale_range[0], self.scale_range[1], size=n)
        else:
            scales = np.random.uniform(self.scale_range[0], self.scale_range[1], size=(n, 2))
        scales = np.where(small, 1.0, scales)
        if self.isotropically_rescaled:
            bboxes[:, 2] *= scales
            bboxes[:, 3] *= scales
        else:
            bboxes[:, 2] *= scales[:, 0]
            bboxes[:, 3] *= scales[:, 1]

        # 2) 旋转 -> 旋转后取 AABB (HBB 近似)
        if self.angle_range[0] < self.angle_range[1]:
            angles = np.random.uniform(self.angle_range[0], self.angle_range[1], size=n)
            angles = np.where(small, 0.0, angles)
            a = np.radians(angles)
            cos_a = np.abs(np.cos(a))
            sin_a = np.abs(np.sin(a))
            w_px = bboxes[:, 2] * w
            h_px = bboxes[:, 3] * h
            bboxes[:, 2] = (w_px * cos_a + h_px * sin_a) / w
            bboxes[:, 3] = (w_px * sin_a + h_px * cos_a) / h

        # 3) 平移 (像素)
        if self.translate_range[0] < self.translate_range[1]:
            if self.isotropically_translated:
                tr = np.random.randint(self.translate_range[0], self.translate_range[1],
                                       size=n).astype(np.float64)
                tr = np.where(small, 0.0, tr)
            else:
                tr = np.random.randint(self.translate_range[0], self.translate_range[1],
                                       size=(n, 2)).astype(np.float64)
                tr = np.where(small[:, None], 0.0, tr)
            if self.isotropically_translated:
                bboxes[:, 0] += tr / w
                bboxes[:, 1] += tr / h
            else:
                bboxes[:, 0] += tr[:, 0] / w
                bboxes[:, 1] += tr[:, 1] / h

        bboxes[:, 2] = np.clip(bboxes[:, 2], 0.0, 1.0)
        bboxes[:, 3] = np.clip(bboxes[:, 3], 0.0, 1.0)
        return bboxes

    def __call__(self, label):
        """对 get_image_and_label 返回的 label dict 施加噪声 (原地)"""
        inst = label.get("instances")
        if inst is not None and len(inst) > 0:
            new = self.apply(inst.bboxes, label.get("ori_shape"))
            inst.bboxes[:] = new
        return label


class NoisyYOLODataset:
    """包装器: 在 ultralytics YOLODataset 上叠加 NBBOX。

    通过 build 模块级开关 NBBOX_CONFIG 控制是否启用与参数。
    """

    def __init__(self, *args, nbbox=None, **kwargs):
        self.nbbox = nbbox
        import ultralytics.data.dataset as uds
        self._base = uds.YOLODataset
        self._dataset = self._base(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._dataset, name)

    def __len__(self):
        return len(self._dataset)

    def __iter__(self):
        return iter(self._dataset)

    def __getitem__(self, i):
        return self._dataset[i]

    def get_image_and_label(self, index):
        label = self._dataset.get_image_and_label(index)
        # 仅在训练 (augment=True) 且启用 NBBOX 时施加噪声
        if self.nbbox is not None and getattr(self._dataset, "augment", False):
            self.nbbox(label)
        return label


def patch_yolodataset(nbbox_config):
    """将 ultralytics.data.build 模块中的 YOLODataset 替换为 NBBOX 版本。

    nbbox_config: dict 或 None。None 表示关闭 NBBOX (对照实验)。
    """
    import ultralytics.data.build as build
    import ultralytics.data.dataset as uds

    orig = uds.YOLODataset
    nbbox = NoisyBBox(**nbbox_config) if nbbox_config else None

    class _NoisyDataset(orig):
        def get_image_and_label(self, index):
            label = super().get_image_and_label(index)
            if nbbox is not None and getattr(self, "augment", False):
                inst = label.get("instances")
                if inst is not None and len(inst) > 0:
                    new = nbbox.apply(inst.bboxes, label.get("ori_shape"))
                    inst.bboxes[:] = new
            return label

    build.YOLODataset = _NoisyDataset
    return _NoisyDataset
