"""
比赛评分脚本 — 按比赛加权公式对 5 个模型计算总分并寻找最优置信度阈值

比赛评分公式:
  Recall 得分:    r<=0.85: S_r = r/0.85*60 ;  r>0.85: S_r = 60+(r-0.85)/0.15*40
  误检率得分:     f<=0.2 : S_f = 100-f/0.2*40 ; f>0.2: S_f = 60-(f-0.2)/0.8*60
  推理时间得分:   t<=20ms: S_t = 100-t/20*20 ; t>20ms: S_t = 0
  总分 = 3/7*S_r + 3/7*S_f + 1/7*S_t

方法:
  每个模型以 conf=0.001 推理一次, 保存所有框;
  然后在多个置信度阈值下与真值匹配 (IoU>=0.5), 计算 Recall 与误检率
  (误检率 = 误检数/总检测数 = 1-Precision), 找出总分最高的阈值。

用法:
  python model/competition_score.py                          # 跑 MODELS 列表全部模型
  python model/competition_score.py --models NBBOX           # 只测名称含关键字的模型(逗号分隔)
  python model/competition_score.py --weights D:\\path\\best.pt --name 我的模型
                                                             # 直接指定任意权重(无需改代码)
  python model/competition_score.py --weights "A\\best.pt,B\\best.pt" --name "模型A,模型B"
"""

import argparse
import glob
import os
import re
import time

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = r"D:\Kilig\PycharmProjects\PythonProject23"
IMG_DIR = os.path.join(ROOT, r"data\data\images\test")
LABEL_DIR = os.path.join(ROOT, r"data\data\labels\test")
IMGSZ = 640
MATCH_IOU = 0.5          # 比赛判定检测正确的 IoU 阈值 (假设, 常见为 0.5)
CONF_SWEEP = [round(c, 2) for c in np.arange(0.05, 0.96, 0.05)]

MODELS = [
    ("YOLO11m(文档改进)", r"model\model\weights15\weights\best.pt"),
    ("YOLO11m+舰船预训练", r"model\model\weights115\weights\best.pt"),
    ("YOLOv8m", r"model\model\weights12\weights\best.pt"),
    ("YOLO11m+data2全量增强", r"model\model\weights116\weights\best.pt"),
    ("YOLO11m+全量增强", r"model\model\weights110\weights\best.pt"),
    ("NBBOX(weights4)", r"model\weights (4)\weights\best.pt"),
    ("NBBOX-expand", r"model\weights (4)\weights\NBBOX模型优化成果\06_训练记录\expand\weights\best.pt"),
    ("NBBOX-mild", r"model\weights (4)\weights\NBBOX模型优化成果\06_训练记录\nbbox_mild\weights\best.pt"),
    # 路径含 * 时运行时用 glob 解析, 规避中文目录在脚本里的编码问题
    ("NBBOX-expand-02", r"model\weights (4)\weights\NBBOX*\02_*\expand_best.pt"),
]


# ========== 比赛评分公式 ==========
def score_recall(r):
    if r <= 0.85:
        return r / 0.85 * 60
    return 60 + (r - 0.85) / 0.15 * 40


def score_fdr(f):
    if f <= 0.2:
        return 100 - f / 0.2 * 40
    return 60 - (f - 0.2) / 0.8 * 60


def score_time(t_ms):
    if t_ms <= 20:
        return 100 - t_ms / 20 * 20
    return 0.0


def total_score(sr, sf, st):
    return 3 / 7 * sr + 3 / 7 * sf + 1 / 7 * st


def box_iou(a, b):
    """两组框的 IoU 矩阵, a:(N,4) b:(M,4) xyxy"""
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def load_gt():
    """读取 test 集真值标签 -> {文件名前缀: (classes, boxes_xyxy)}"""
    img_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
    img_files = sorted(f for f in os.listdir(IMG_DIR)
                       if os.path.splitext(f)[1].lower() in img_exts)
    gts = {}
    for fname in img_files:
        stem = os.path.splitext(fname)[0]
        txt = os.path.join(LABEL_DIR, stem + ".txt")
        h, w = cv2.imread(os.path.join(IMG_DIR, fname)).shape[:2]
        boxes, clss = [], []
        if os.path.exists(txt):
            for line in open(txt, encoding="utf-8"):
                parts = line.split()
                if len(parts) < 5:
                    continue
                c, cx, cy, bw, bh = int(parts[0]), *map(float, parts[1:5])
                boxes.append([(cx - bw / 2) * w, (cy - bh / 2) * h,
                              (cx + bw / 2) * w, (cy + bh / 2) * h])
                clss.append(c)
        gts[stem] = (np.array(clss), np.array(boxes))
    return img_files, gts


def eval_at_conf(all_preds, gts, img_files, conf):
    """在给定阈值下贪心匹配, 返回 (recall, fdr)"""
    total_tp = total_gt = total_det = 0
    for fname in img_files:
        stem = os.path.splitext(fname)[0]
        gt_cls, gt_boxes = gts[stem]
        preds = all_preds.get(stem, np.zeros((0, 6)))  # x1y1x2y2 conf cls
        preds = preds[preds[:, 4] >= conf]
        total_gt += len(gt_cls)
        total_det += len(preds)
        if len(preds) == 0 or len(gt_cls) == 0:
            continue
        # 按类别匹配
        for c in np.unique(gt_cls):
            g = gt_boxes[gt_cls == c]
            p = preds[preds[:, 5] == c]
            if len(p) == 0:
                continue
            p = p[p[:, 4].argsort()[::-1]]  # 按置信度降序
            iou = box_iou(p[:, :4], g)
            matched_gt = set()
            tp = 0
            for i in range(len(p)):
                best_j = -1
                best_iou = MATCH_IOU
                for j in range(len(g)):
                    if j not in matched_gt and iou[i, j] >= best_iou:
                        best_iou, best_j = iou[i, j], j
                if best_j >= 0:
                    tp += 1
                    matched_gt.add(best_j)
            total_tp += tp
    recall = total_tp / max(total_gt, 1)
    fp = total_det - total_tp
    fdr = fp / max(total_det, 1)   # 误检率 = 误检数 / 总检测数
    return recall, fdr


def auto_name(path):
    """从权重路径推断一个可读的显示名"""
    parts = [x for x in re.split(r"[\\/]+", path) if x]
    if not parts:
        return "model"
    if parts[-1].lower() in ("best.pt", "last.pt"):
        for seg in reversed(parts[:-1]):
            if seg.lower() != "weights":
                return seg
    return os.path.splitext(parts[-1])[0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="比赛评分")
    parser.add_argument("--models", default="",
                        help="只测 MODELS 列表中名称包含这些关键字的模型, 逗号分隔; 默认全部")
    parser.add_argument("--weights", default="",
                        help="直接指定权重路径(绝对/相对均可), 多个用逗号分隔; 指定后忽略 MODELS")
    parser.add_argument("--name", default="",
                        help="配合 --weights 的显示名, 多个用逗号分隔; 缺省从路径自动推断")
    args = parser.parse_args()

    if args.weights:
        paths = [p.strip() for p in args.weights.split(",") if p.strip()]
        names = [n.strip() for n in args.name.split(",") if n.strip()]
        models = [(names[i] if i < len(names) else auto_name(p), p)
                  for i, p in enumerate(paths)]
    else:
        keywords = [k.strip().lower() for k in args.models.split(",") if k.strip()]
        models = [m for m in MODELS
                  if not keywords or any(k in m[0].lower() for k in keywords)]
        if not models:
            raise SystemExit(f"没有匹配的模型: {args.models}")

    img_files, gts = load_gt()
    total_gt = sum(len(c) for c, _ in gts.values())
    print(f"测试集: {len(img_files)} 张图, {total_gt} 个真值目标, "
          f"匹配阈值 IoU>={MATCH_IOU}")

    t_total = time.time()
    summary = []

    for name, rel_path in models:
        weights = os.path.join(ROOT, rel_path)
        if "*" in weights:
            hits = glob.glob(weights)
            weights = hits[0] if hits else weights
        if not os.path.exists(weights):
            print(f"[跳过] {name}: 权重不存在")
            continue
        print(f"\n{'='*70}\n{name} ...")
        model = YOLO(weights)

        # 低阈值推理一次, 拿到所有候选框
        t0 = time.time()
        results = model.predict(IMG_DIR, conf=0.001, iou=0.7,
                                imgsz=IMGSZ, verbose=False)
        infer_ms = (time.time() - t0) / len(img_files) * 1000

        all_preds = {}
        for r in results:
            stem = os.path.splitext(os.path.basename(r.path))[0]
            if r.boxes is not None and len(r.boxes) > 0:
                xyxy = r.boxes.xyxy.cpu().numpy()
                conf = r.boxes.conf.cpu().numpy()
                cls = r.boxes.cls.cpu().numpy().astype(int)
                all_preds[stem] = np.hstack([xyxy, conf[:, None], cls[:, None]])
            else:
                all_preds[stem] = np.zeros((0, 6))

        st = score_time(infer_ms)
        print(f"  平均推理: {infer_ms:.1f} ms/张 -> S_t={st:.1f}")

        # 扫描阈值
        best = None
        for conf in CONF_SWEEP:
            r, f = eval_at_conf(all_preds, gts, img_files, conf)
            sr, sf = score_recall(r), score_fdr(f)
            tot = total_score(sr, sf, st)
            if best is None or tot > best[0]:
                best = (tot, conf, r, f, sr, sf)
        tot, conf, r, f, sr, sf = best
        summary.append((tot, name, conf, r, f, sr, sf, st, infer_ms))
        print(f"  最优阈值 conf={conf:.2f}: Recall={r:.4f}(S_r={sr:.1f}) "
              f"误检率={f:.4f}(S_f={sf:.1f}) -> 总分={tot:.2f}")

    # ========== 排名 ==========
    summary.sort(reverse=True)
    print(f"\n{'='*70}")
    print("【比赛总分排名】 (总分 = 3/7*S_r + 3/7*S_f + 1/7*S_t)")
    print(f"  {'模型':<22s} {'总分':>7s} {'conf':>5s} {'Recall':>8s} "
          f"{'误检率':>8s} {'S_r':>6s} {'S_f':>6s} {'S_t':>6s} {'ms/张':>7s}")
    for tot, name, conf, r, f, sr, sf, st, ms in summary:
        print(f"  {name:<22s} {tot:7.2f} {conf:5.2f} {r:8.4f} {f:8.4f} "
              f"{sr:6.1f} {sf:6.1f} {st:6.1f} {ms:7.1f}")
    print(f"\n★ 比赛推荐: {summary[0][1]}  (conf={summary[0][2]:.2f}, "
          f"总分={summary[0][0]:.2f})")
    print(f"总耗时 {(time.time()-t_total)/60:.1f} 分钟")
