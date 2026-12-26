"""
YOLO11 遥感目标检测 - Flask 测试服务
"""

import os
import base64
import io
from pathlib import Path

import cv2
import torch
import numpy as np
from flask import Flask, request, jsonify, render_template
from ultralytics import YOLO
from PIL import Image

# ========== 配置 ==========
MODEL_PATH = "model/model/weights12/weights/best.pt"  # 训练后的最佳模型（weights12）
FALLBACK_MODEL = "model/yolo11s.pt"         # 若无训练模型则用预训练
MAX_IMAGE_SIZE = 20 * 1024 * 1024           # 最大上传 20MB
CONF_THRESHOLD = 0.25                       # 置信度阈值
IOU_THRESHOLD = 0.45                        # NMS阈值
TILE_SIZE = 640                             # 大图分块尺寸
TILE_OVERLAP = 0.3                          # 分块重叠率

# ========== 类别名称和颜色 ==========
CLASS_NAMES = {
    0: "HM", 1: "LQS", 2: "QHS", 3: "MS",
    4: "A1_SU-35", 5: "A2_C-130", 6: "A3_C-17", 7: "A4_C-5",
    8: "A5_F-16", 9: "A6_TU-160", 10: "A7_E-3", 11: "A8_B-52",
    12: "A9_P-3C", 13: "A10_B-1B", 14: "A11_E-8", 15: "A12_TU-22",
    16: "A13_F-15", 17: "A14_KC-135", 18: "A15_F-22", 19: "A16_FA-18",
    20: "A17_TU-95", 21: "A18_KC-10", 22: "A19_SU-34", 23: "A20_SU-24",
    24: "FSC",
}
CLASS_COLORS = {i: tuple(np.random.randint(50, 255, 3).tolist()) for i in range(25)}
SHIP_IDS = {0, 1, 2, 3}          # 舰船
AIRCRAFT_IDS = set(range(4, 24))  # 飞机（A1~A20）
VEHICLE_IDS = {24}                # 发射车

app = Flask(__name__)

# ========== 加载模型 ==========
def load_model():
    if os.path.exists(MODEL_PATH):
        path = MODEL_PATH
    elif os.path.exists(FALLBACK_MODEL):
        path = FALLBACK_MODEL
    else:
        raise FileNotFoundError(f"未找到模型: {MODEL_PATH} 或 {FALLBACK_MODEL}")

    model = YOLO(path)
    device = 0 if torch.cuda.is_available() else "cpu"
    model.to(device)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"模型加载完成: {path}")
    print(f"推理设备: {gpu_name}")
    return model

model = load_model()


# ========== 大图分块推理 ==========
def tile_inference(image, model, tile_size=TILE_SIZE, overlap=TILE_OVERLAP, conf_thresh=CONF_THRESHOLD, iou_thresh=IOU_THRESHOLD):
    """对超大图像进行滑窗分块推理并合并结果"""
    h, w = image.shape[:2]

    # 如果图片小于tile_size，直接推理
    if h <= tile_size and w <= tile_size:
        results = model(image, conf=CONF_THRESHOLD, iou=IOU_THRESHOLD, verbose=False)
        return results[0]

    stride = int(tile_size * (1 - overlap))
    all_boxes = []

    for y in range(0, h, stride):
        for x in range(0, w, stride):
            x1, y1 = x, y
            x2 = min(x + tile_size, w)
            y2 = min(y + tile_size, h)

            tile = image[y1:y2, x1:x2]
            if tile.shape[0] < 32 or tile.shape[1] < 32:
                continue

            results = model(tile, conf=conf_thresh, iou=iou_thresh, verbose=False)
            if results[0].boxes is None:
                continue

            boxes = results[0].boxes.data.cpu().numpy().copy()
            # 将 tile 坐标映射回原图坐标
            boxes[:, 0] += x1
            boxes[:, 1] += y1
            boxes[:, 2] += x1
            boxes[:, 3] += y1
            all_boxes.append(boxes)

    if not all_boxes:
        return None

    all_boxes = np.vstack(all_boxes)

    # NMS 合并重复检测
    from ultralytics.utils.ops import non_max_suppression
    import torch
    fake_result = torch.from_numpy(all_boxes).unsqueeze(0)
    nms_result = non_max_suppression(fake_result, conf_thres=conf_thresh, iou_thres=iou_thresh)
    return nms_result[0].cpu().numpy() if len(nms_result[0]) > 0 else None


def draw_detections(image, detections):
    """在图像上绘制检测框"""
    img = image.copy()
    overlay = img.copy()
    class_counts = {}

    if detections is None:
        return img, class_counts

    if isinstance(detections, np.ndarray):
        boxes_data = detections
    else:
        boxes_data = detections.cpu().numpy() if hasattr(detections, 'cpu') else detections

    for det in boxes_data:
        x1, y1, x2, y2 = map(int, det[:4])
        conf = float(det[4])
        cls_id = int(det[5])
        cls_name = CLASS_NAMES.get(cls_id, f"cls_{cls_id}")
        color = CLASS_COLORS.get(cls_id, (0, 255, 0))

        class_counts[cls_name] = class_counts.get(cls_name, 0) + 1

        # 画矩形框
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        # 半透明填充
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
        # 标签背景
        label = f"{cls_name} {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(img, (x1, y1 - th - 8), (x1 + tw + 6, y1), color, -1)
        cv2.putText(img, label, (x1 + 3, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 255), 2)

    # 叠加半透明效果
    cv2.addWeighted(overlay, 0.15, img, 0.85, 0, img)
    return img, class_counts


# ========== 路由 ==========
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "未上传图片"}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "未选择图片"}), 400

    # 读取前端传入的阈值
    conf = float(request.form.get("conf", CONF_THRESHOLD))
    iou = float(request.form.get("iou", IOU_THRESHOLD))

    # 读取上传的图片
    image_bytes = file.read()
    if len(image_bytes) > MAX_IMAGE_SIZE:
        return jsonify({"error": "图片过大，请压缩后上传（最大20MB）"}), 400

    nparr = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if image is None:
        return jsonify({"error": "图片解码失败"}), 400

    h, w = image.shape[:2]
    use_tile = (h > 2000 or w > 2000)

    # 推理
    if use_tile:
        detections = tile_inference(image, model, conf_thresh=conf, iou_thresh=iou)
        method = "tile"
    else:
        results = model(image, conf=conf, iou=iou, verbose=False)
        detections = results[0].boxes.data if results[0].boxes is not None else None
        method = "direct"

    # 绘制结果
    result_img, class_counts = draw_detections(image, detections)

    # 统计大类
    total = sum(class_counts.values())
    ship_total = 0
    aircraft_total = 0
    vehicle_total = 0
    for cls_name, count in class_counts.items():
        cls_id = [k for k, v in CLASS_NAMES.items() if v == cls_name]
        if cls_id and cls_id[0] in SHIP_IDS:
            ship_total += count
        elif cls_id and cls_id[0] in AIRCRAFT_IDS:
            aircraft_total += count
        elif cls_id and cls_id[0] in VEHICLE_IDS:
            vehicle_total += count

    # 缩放结果图用于展示（最大1200px宽）
    display_h, display_w = result_img.shape[:2]
    max_display_w = 1200
    if display_w > max_display_w:
        scale = max_display_w / display_w
        new_w = max_display_w
        new_h = int(display_h * scale)
        display_img = cv2.resize(result_img, (new_w, new_h))
    else:
        display_img = result_img

    # 编码为 base64
    _, buffer = cv2.imencode(".jpg", display_img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    img_b64 = base64.b64encode(buffer).decode("utf-8")

    return jsonify({
        "image": f"data:image/jpeg;base64,{img_b64}",
        "width": w,
        "height": h,
        "method": method,
        "total": total,
        "class_counts": class_counts,
        "summary": {
            "舰船": ship_total,
            "飞机": aircraft_total,
            "发射车": vehicle_total,
        },
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
