"""按评分标准测试: 召回率 / 虚警率 随置信度阈值变化 (IoU=0.5 匹配)

在 数据集/test (带标签) 上:
  recall = TP/(TP+FN)     (评分标准: >= 85%)
  far    = FP/(TP+FP)     (虚警率, 评分标准: <= 20%, 等价 precision>=80%)
"""
import os, glob
import numpy as np
from pathlib import Path
from ultralytics import YOLO

MODEL = r"D:\Competition\Challenge\weights\best.pt"
IMG_DIR = r"D:\Competition\Challenge\数据集\test\images"
LBL_DIR = r"D:\Competition\Challenge\数据集\test\labels"
IOU_THR = 0.5
IMG = 640

NAMES = ['HM','LQS','QHS','MS','A1_SU-35','A2_C-130','A3_C-17','A4_C-5','A5_F-16',
         'A6_TU-160','A7_E-3','A8_B-52','A9_P-3C','A10_B-1B','A11_E-8','A12_TU-22',
         'A13_F-15','A14_KC-135','A15_F-22','A16_FA-18','A17_TU-95','A18_KC-10',
         'A19_SU-34','A20_SU-24','FSC']


def load_gt(txt):
    if not os.path.exists(txt):
        return np.zeros((0, 5))
    boxes = []
    with open(txt, encoding='utf-8-sig', errors='ignore') as f:
        for line in f:
            line = line.strip()
            if not line or line.split()[0].isdigit() is False:
                # 兼容 classes.txt 等非标签行
                try:
                    float(line.split()[0])
                except Exception:
                    continue
            parts = list(map(float, line.split()))
            if len(parts) < 5:
                continue
            cid, cx, cy, w, h = parts[:5]
            boxes.append([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, cid])
    return np.array(boxes).reshape(-1, 5) if boxes else np.zeros((0, 5))


def iou(a, b):
    ix1 = max(a[0], b[0]); iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2]); iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1); ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def main():
    files = sorted(glob.glob(os.path.join(IMG_DIR, "*.*")))
    gts, preds, whs = [], [], []
    model = YOLO(MODEL)
    print(f"推理 {len(files)} 张测试图 (imgsz={IMG}, conf=0.001 取候选)...")
    for fp_ in files:
        stem = Path(fp_).stem
        gt = load_gt(os.path.join(LBL_DIR, stem + ".txt"))
        res = model(fp_, imgsz=IMG, conf=0.001, iou=0.7, verbose=False)[0]
        h, w = res.orig_shape
        whs.append((w, h))
        gts.append(gt)
        if res.boxes is not None and len(res.boxes):
            b = res.boxes.xyxy.cpu().numpy()      # 已是原始图像像素坐标
            c = res.boxes.conf.cpu().numpy()
            cl = res.boxes.cls.cpu().numpy().astype(int)
            preds.append(np.hstack([b, c[:, None], cl[:, None]]))
        else:
            preds.append(np.zeros((0, 6)))

    # 逐阈值计算
    print(f"\n{'阈值':>5} | {'TP':>5} {'FP':>6} {'FN':>5} | {'召回率':>7} {'虚警率':>7} | 达标?")
    for thr in [0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]:
        tp = fp = fn = 0
        for pimg, gimg_n, (w, h) in zip(preds, gts, whs):
            p = pimg[pimg[:, 4] >= thr]
            if len(gimg_n):
                g = gimg_n.copy()
                g[:, :4] = g[:, :4] * np.array([w, h, w, h])  # GT 归一化 -> 像素
            else:
                g = gimg_n
            gt_used = np.zeros(len(g), bool)
            for bx in p[np.argsort(-p[:, 4])]:
                bx_cls = int(bx[5])
                cand = [i for i in range(len(g)) if not gt_used[i] and int(g[i, 4]) == bx_cls]
                if not cand:
                    fp += 1
                    continue
                best_i, best_iou = -1, -1
                for i in cand:
                    v = iou(bx[:4], g[i, :4])
                    if v > best_iou:
                        best_iou, best_i = v, i
                if best_iou >= IOU_THR:
                    tp += 1
                    gt_used[best_i] = True
                else:
                    fp += 1
            fn += int((~gt_used).sum())
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        far = fp / (tp + fp) if (tp + fp) else 0.0
        ok = (recall >= 0.85) and (far <= 0.20)
        print(f"{thr:5.2f} | {tp:5d} {fp:6d} {fn:5d} | {recall:7.3f} {far:7.3f} | {'✅达标' if ok else '❌'}")

    # 汇总在 conf=0.25 下的 per-class 召回/虚警
    print("\n--- conf=0.25 各类召回率 (仅列出测试集有目标的类) ---")
    per_cls = {i: [0, 0, 0] for i in range(25)}  # tp, fp, fn
    for pimg, gimg_n, (w, h) in zip(preds, gts, whs):
        p = pimg[pimg[:, 4] >= 0.25]
        if len(gimg_n):
            g = gimg_n.copy()
            g[:, :4] = g[:, :4] * np.array([w, h, w, h])
        else:
            g = gimg_n
        gt_used = np.zeros(len(g), bool)
        for bx in p[np.argsort(-p[:, 4])]:
            bx_cls = int(bx[5])
            cand = [i for i in range(len(g)) if not gt_used[i] and int(g[i, 4]) == bx_cls]
            if not cand:
                per_cls[bx_cls][1] += 1
                continue
            best_i, best_iou = -1, -1
            for i in cand:
                v = iou(bx[:4], g[i, :4])
                if v > best_iou:
                    best_iou, best_i = v, i
            if best_iou >= IOU_THR:
                per_cls[bx_cls][0] += 1
                gt_used[best_i] = True
            else:
                per_cls[bx_cls][1] += 1
        for i in range(25):
            per_cls[i][2] += int((~gt_used & (g[:, 4] == i) if len(g) else np.zeros(0)).sum())
    for i in range(25):
        tp, fp, fn = per_cls[i]
        if tp + fn == 0 and fp == 0:
            continue
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        far = fp / (tp + fp) if (tp + fp) else 0.0
        print(f"  {i:2d} {NAMES[i]:<10s} TP={tp:3d} FP={fp:3d} FN={fn:3d}  召回={rec:.3f} 虚警={far:.3f}")


if __name__ == "__main__":
    main()
