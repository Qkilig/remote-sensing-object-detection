"""
模型推理脚本 — YOLO11m data2 全量增强 (weights116) 【本地适配版】

用法（用本项目自带环境 tiaozhanbei 运行）:
  D:\Competition\Challenge\tiaozhanbei\python.exe predict_weights116_local.py
  D:\Competition\Challenge\tiaozhanbei\python.exe predict_weights116_local.py --input <图片目录>
  D:\Competition\Challenge\tiaozhanbei\python.exe predict_weights116_local.py --save-txt

模型:  D:\Competition\Challenge\weights\best.pt   (YOLO11m 全量增强, data2)
输入:  D:\Competition\Challenge\数据集\test\images  (本地 259 张测试图)
输出:  D:\Competition\Challenge\weights\predict_results_weights116\  (标注图 + YOLO标签 + 统计)

注意:
  1. 本机无 GPU, CPU 推理, 259 张图预计需要几分钟。
  2. 本地 数据集\data 的 val 目录为空, --eval 无法使用。
  3. 原脚本 ROOT 指向 D:\Kilig\... 已改成本地路径。
"""

import os
import cv2
from pathlib import Path
from ultralytics import YOLO
import argparse

# ========== 路径（已适配本机） ==========
ROOT = r"D:\Competition\Challenge"
MODEL_PATH = os.path.join(ROOT, r"weights\best.pt")
INPUT_DIR = os.path.join(ROOT, r"数据集\test\images")
DATA_YAML = os.path.join(ROOT, r"数据集\data\dataset.yaml")
OUTPUT_DIR = os.path.join(ROOT, r"weights\predict_results_weights116")

# 25 类名称 (与 data2/data/dataset.yaml 一致)
CLASS_NAMES = [
    "HM", "LQS", "QHS", "MS",
    "A1_SU-35", "A2_C-130", "A3_C-17", "A4_C-5", "A5_F-16",
    "A6_TU-160", "A7_E-3", "A8_B-52", "A9_P-3C", "A10_B-1B",
    "A11_E-8", "A12_TU-22", "A13_F-15", "A14_KC-135", "A15_F-22",
    "A16_FA-18", "A17_TU-95", "A18_KC-10", "A19_SU-34", "A20_SU-24",
    "FSC"
]

# 默认阈值 (与训练时一致: imgsz=640, iou=0.7)
CONF_THRESH = 0.25
IOU_THRESH = 0.7
IMGSZ = 640


def save_yolo_label(txt_path, detections, img_w, img_h):
    """将检测结果保存为 YOLO 归一化格式标签 (class cx cy w h [conf])"""
    lines = []
    for det in detections:
        x1, y1, x2, y2, conf, cls_id = det
        cx = ((x1 + x2) / 2) / img_w
        cy = ((y1 + y2) / 2) / img_h
        w = (x2 - x1) / img_w
        h = (y2 - y1) / img_h
        lines.append(f"{int(cls_id)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f} {conf:.4f}")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="YOLO11m weights116 (data2 全量增强) 推理 [本地版]")
    parser.add_argument("--model", default=MODEL_PATH, help="模型权重路径")
    parser.add_argument("--input", default=INPUT_DIR, help="输入图片目录")
    parser.add_argument("--output", default=OUTPUT_DIR, help="输出目录")
    parser.add_argument("--conf", type=float, default=CONF_THRESH, help="置信度阈值")
    parser.add_argument("--iou", type=float, default=IOU_THRESH, help="NMS IoU 阈值")
    parser.add_argument("--imgsz", type=int, default=IMGSZ, help="推理尺寸")
    parser.add_argument("--save-txt", action="store_true", help="保存 YOLO 格式标签")
    parser.add_argument("--nosave", action="store_true", help="不保存标注图（仅统计）")
    parser.add_argument("--eval", action="store_true", help="在 val 集上评估并打印 mAP（本地 val 为空, 不可用）")
    args = parser.parse_args()

    OUT_DIR = Path(args.output)
    IMG_DIR = OUT_DIR / "images"       # 标注图
    LABEL_DIR = OUT_DIR / "labels"     # YOLO 标签
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    IMG_DIR.mkdir(exist_ok=True)
    if args.save_txt:
        LABEL_DIR.mkdir(exist_ok=True)

    # ========== 加载模型 ==========
    print(f"加载模型: {args.model}")
    model = YOLO(args.model)
    print(f"模型类型: {model.model.__class__.__name__}")
    print(f"类别数:   {len(CLASS_NAMES)}")

    # ========== (可选) val 集评估 ==========
    if args.eval:
        print("\n" + "=" * 60)
        print(f"在 val 集上评估 (data={DATA_YAML}) ...")
        metrics = model.val(data=DATA_YAML, split="val", imgsz=args.imgsz,
                            conf=args.conf, iou=args.iou, verbose=True)
        print(f"  mAP50-95: {metrics.box.map:.4f}")
        print(f"  mAP50:    {metrics.box.map50:.4f}")
        print(f"  mAP75:    {metrics.box.map75:.4f}")
        print("=" * 60 + "\n")

    # ========== 读取所有图片 ==========
    img_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
    img_files = sorted([
        f for f in os.listdir(args.input)
        if os.path.splitext(f)[1].lower() in img_exts
    ])
    if not img_files:
        raise FileNotFoundError(f"输入目录中没有找到图片: {args.input}")
    print(f"输入图片数: {len(img_files)}")
    print(f"输出目录:   {OUT_DIR}")

    # ========== 推理 ==========
    total_detections = 0
    imgs_with_det = 0
    class_stats = {i: 0 for i in range(len(CLASS_NAMES))}

    for idx, fname in enumerate(img_files):
        img_path = os.path.join(args.input, fname)

        # 推理
        results = model(img_path, conf=args.conf, iou=args.iou,
                        imgsz=args.imgsz, verbose=False)
        result = results[0]

        # 提取检测结果
        detections = []
        if result.boxes is not None and len(result.boxes) > 0:
            boxes = result.boxes.xyxy.cpu().numpy()
            confs = result.boxes.conf.cpu().numpy()
            cls_ids = result.boxes.cls.cpu().numpy().astype(int)

            for i in range(len(boxes)):
                detections.append([*boxes[i], float(confs[i]), int(cls_ids[i])])

        total_detections += len(detections)
        if len(detections) > 0:
            imgs_with_det += 1
        for det in detections:
            class_stats[int(det[5])] = class_stats.get(int(det[5]), 0) + 1

        # 保存标注图
        if not args.nosave:
            img = result.plot()  # Ultralytics 自带绘图
            save_path = IMG_DIR / Path(fname).with_suffix('.jpg').name
            cv2.imwrite(str(save_path), img)

        # 保存 YOLO 标签
        if args.save_txt:
            h, w = result.orig_shape
            save_yolo_label(LABEL_DIR / (Path(fname).stem + ".txt"),
                            detections, w, h)

        # 进度
        if (idx + 1) % 100 == 0 or idx == len(img_files) - 1:
            print(f"  进度: {idx+1}/{len(img_files)}, 已检测 {total_detections} 个目标")

    # ========== 统计 ==========
    print("\n" + "=" * 60)
    print("检测完成!")
    print(f"  图片总数:     {len(img_files)}")
    print(f"  检测目标数:   {total_detections}")
    print(f"  平均每图:     {total_detections / max(len(img_files), 1):.2f} 个")
    print(f"  有目标图片:   {imgs_with_det} 张")

    print(f"\n  各类检测数:")
    for cid in sorted(class_stats.keys()):
        count = class_stats[cid]
        if count > 0:
            print(f"    {cid:2d} ({CLASS_NAMES[cid]:<12s}): {count:4d}")

    if not args.nosave:
        print(f"\n  标注图保存:   {IMG_DIR}")
    if args.save_txt:
        print(f"  标签保存:     {LABEL_DIR}")
    print("=" * 60)
