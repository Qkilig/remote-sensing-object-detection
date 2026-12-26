"""RareCopyPaste 冒烟测试: (A) 单元测试  (B) 真实数据集管线测试"""
import random
import numpy as np
import cv2

NAMES = ['HM','LQS','QHS','MS','A1_SU-35','A2_C-130','A3_C-17','A4_C-5','A5_F-16',
         'A6_TU-160','A7_E-3','A8_B-52','A9_P-3C','A10_B-1B','A11_E-8','A12_TU-22',
         'A13_F-15','A14_KC-135','A15_F-22','A16_FA-18','A17_TU-95','A18_KC-10',
         'A19_SU-34','A20_SU-24','FSC']

# 模拟数据集: 类0极稀有(count=1), 类4极常见(count=1000)
FAKE_COUNTS = [1] + [1000]*24

class FakeDS:
    def __init__(self, donor):
        self._donor = donor
    def __len__(self):
        return 1
    def get_indexes(self):
        return 0
    def get_image_and_label(self, i):
        return self._donor

def unit_test():
    from ultralytics.utils.instance import Instances
    from ultralytics.data.augment import RareCopyPaste

    im_cur = np.full((640, 640, 3), 120, np.uint8)     # 当前图(灰)
    im_don = np.full((640, 640, 3), 200, np.uint8)     # 捐赠图(亮)
    # 捐赠: 类0 小目标 20x20 (area=400 < small_thr) ; 类4 大目标 100x100
    inst_donor = Instances(np.array([[100,100,120,120],[300,300,400,400]], dtype=np.float32),
                           segments=np.zeros((0, 1000, 2), dtype=np.float32),
                           bbox_format='xyxy', normalized=False)
    inst_donor.normalize(640, 640)
    donor = {'img': im_don, 'instances': inst_donor, 'cls': np.array([[0.], [4.]])}
    inst_cur = Instances(np.array([[500,500,520,520]], dtype=np.float32),
                         segments=np.zeros((0, 1000, 2), dtype=np.float32),
                         bbox_format='xyxy', normalized=False)
    inst_cur.normalize(640, 640)
    cur = {'img': im_cur.copy(), 'instances': inst_cur, 'cls': np.array([[5.]])}

    # ---- (A1) 稀有类偏置: p=0.5 -> k=1, 应几乎总是选类0 ----
    rcp = RareCopyPaste(dataset=FakeDS(donor), pre_transform=None, p=0.5,
                        class_counts=FAKE_COUNTS, rare_power=2.0, small_thr=900.0,
                        scale_range=(1.2, 2.0), ioa_thr=0.3, n_donors=1)
    sel0 = sel4 = 0
    for _ in range(30):
        out = rcp(dict(cur))
        added = np.asarray(out['cls']).reshape(-1).astype(int)[1:]  # 原1个+新增
        if 0 in added: sel0 += 1
        if 4 in added: sel4 += 1
    print(f"[A1] 稀有类偏置: 30次中选中类0(稀有)={sel0}次, 类4(常见)={sel4}次  (期望: 类0占绝对多数)")

    # ---- (A2) 小目标放大: p=1.0 -> 两个都选中, 类0 面积应显著变大 ----
    rcp2 = RareCopyPaste(dataset=FakeDS(donor), pre_transform=None, p=1.0,
                         class_counts=FAKE_COUNTS, rare_power=2.0, small_thr=900.0,
                         scale_range=(1.2, 2.0), ioa_thr=0.3, n_donors=1)
    out = rcp2(dict(cur))
    cls = np.asarray(out['cls']).reshape(-1).astype(int)
    boxes = out['instances'].bboxes  # 已归一化
    h, w = out['img'].shape[:2]
    areas = {}
    for c, b in zip(cls, boxes):
        x1, y1, x2, y2 = b * np.array([w, h, w, h])
        areas[c] = areas.get(c, 0) + (x2 - x1) * (y2 - y1)
    print(f"[A2] 粘贴后面积: 类0(原400)={areas.get(0):.0f}, 类4(原10000)={areas.get(4):.0f}  (期望: 类0显著变大, 类4不变)")
    assert areas.get(4, 0) == 10000.0, "类4(大目标)不应被缩放!"
    assert areas.get(0, 0) > 500, "类0(小目标)应被放大!"

    # ---- (A3) 像素粘贴正确性: 类0 新中心(110,110)附近应为捐赠图颜色200 ----
    px = out['img'][110, 110]
    print(f"[A3] 粘贴区域像素值: {tuple(int(x) for x in px)}  (期望接近200, 原为120)")

    # ---- (A4) 归一化状态: 输出实例应为 normalized=True ----
    print(f"[A4] 输出实例 normalized={out['instances'].normalized}, 实例数={len(out['instances'])} (期望 True / 3)")

def pipeline_test():
    from ultralytics.utils import IterableSimpleNamespace
    from ultralytics.cfg import DEFAULT_CFG
    from ultralytics.data.dataset import YOLODataset
    from ultralytics.data.augment import RareCopyPaste

    data = {'names': {i: n for i, n in enumerate(NAMES)}, 'nc': 25}
    img_path = r'D:\Competition\Challenge\数据集\data\images\train'

    def make_hyp(rare_p, power):
        return IterableSimpleNamespace(**{**vars(DEFAULT_CFG),
            'mosaic': 1.0, 'copy_paste': 0.0, 'mixup': 0.0, 'cutmix': 0.0,
            'rare_copy_paste': rare_p, 'rare_power': power, 'rare_small_thr': 900.0,
            'rare_scale_range': [1.0, 1.6], 'rare_ioa': 0.3, 'rare_n_donors': 1})

    print('构建 baseline 数据集 (rare_copy_paste=0) ...')
    ds0 = YOLODataset(img_path=img_path, imgsz=640, batch_size=1, augment=True,
                      hyp=make_hyp(0.0, 1.0), data=data, task='detect')
    print('构建 增强 数据集 (rare_copy_paste=1.0, rare_power=4.0) ...')
    ds1 = YOLODataset(img_path=img_path, imgsz=640, batch_size=1, augment=True,
                      hyp=make_hyp(1.0, 4.0), data=data, task='detect')

    t0 = [type(t).__name__ for t in ds0.transforms.transforms]
    t1 = [type(t).__name__ for t in ds1.transforms.transforms]
    inner0 = [type(t).__name__ for t in ds0.transforms.transforms[0].transforms]
    inner1 = [type(t).__name__ for t in ds1.transforms.transforms[0].transforms]
    print(f"[B1] baseline 顶层: {t0} / 内层: {inner0}")
    print(f"[B1] 增强   顶层: {t1} / 内层: {inner1}  (内层应含 RareCopyPaste)")
    assert 'RareCopyPaste' in inner1 and 'RareCopyPaste' not in inner0

    M = 100
    random.seed(0); np.random.seed(0)
    counts0 = np.zeros(25, dtype=int); counts1 = np.zeros(25, dtype=int)
    n0 = n1 = 0
    for i in range(M):
        idx = i % len(ds0)
        lab0 = ds0[idx]; lab1 = ds1[idx]
        c0 = np.asarray(lab0['cls']).reshape(-1).astype(int)
        c1 = np.asarray(lab1['cls']).reshape(-1).astype(int)
        counts0 += np.bincount(c0, minlength=25)
        counts1 += np.bincount(c1, minlength=25)
        n0 += len(c0); n1 += len(c1)

    print(f"[B2] {M} 样本: baseline 总实例={n0} (均 {n0/M:.2f}/图), rarecp 总实例={n1} (均 {n1/M:.2f}/图)")
    print("[B2] 各类实例增量 (rarecp - baseline):")
    for i in range(25):
        d = counts1[i] - counts0[i]
        if d != 0:
            print(f"      {i:2d} {NAMES[i]:<10s} {d:+5d}")

    # ---- 预览图 ----
    import os
    prev_dir = r'D:\Competition\Challenge\weights\_rarecp_preview'
    os.makedirs(prev_dir, exist_ok=True)
    for k in range(3):
        lab = ds1[k]
        img = lab['img']
        if hasattr(img, 'cpu'):  # Format 可能已转为 Tensor
            img = img.cpu().numpy()
        img = img.copy()
        if img.ndim == 3 and img.shape[-1] != 3:  # Format 输出为 CHW, 转回 HWC
            img = img.transpose(1, 2, 0)
        img = np.ascontiguousarray(img)
        h, w = img.shape[:2]
        bboxes = lab.get('bboxes')
        if bboxes is None and 'instances' in lab:
            bboxes = lab['instances'].bboxes
        if hasattr(bboxes, 'cpu'):
            bboxes = bboxes.cpu().numpy()
        for c, b in zip(np.asarray(lab['cls']).reshape(-1).astype(int), bboxes):
            x1, y1, x2, y2 = (b * np.array([w, h, w, h])).astype(int)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(img, NAMES[c], (x1, max(y1 - 4, 0)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        cv2.imwrite(os.path.join(prev_dir, f'aug_{k}.jpg'), img)
    print(f"[B3] 预览图已保存: {prev_dir}")

if __name__ == '__main__':
    unit_test()
    print()
    pipeline_test()
    print("\n冒烟测试全部通过!")
