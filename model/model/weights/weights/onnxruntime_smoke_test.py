"""
onnxruntime 冒烟测试 — 用 best.onnx 对单张图片做推理
验证: 会话加载 / 输入输出形状 / 实际检测
"""
import cv2
import numpy as np
import onnxruntime as ort
from pathlib import Path

MODEL = r"D:\Competition\Challenge\weights\best.onnx"
IMG = r"D:\Competition\Challenge\数据集\test\images"

# ---------- 1. 会话信息 ----------
sess = ort.InferenceSession(MODEL, providers=["CPUExecutionProvider"])
inp = sess.get_inputs()[0]
out = sess.get_outputs()[0]
print(f"onnxruntime   : {ort.__version__}")
print(f"输入: name={inp.name}, shape={inp.shape}, type={inp.type}")
print(f"输出: name={out.name}, shape={out.shape}")

# ---------- 2. 预处理 (letterbox -> 640) ----------
imgs = sorted(Path(IMG).glob("*.*"))
img_path = str(imgs[0])
img = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_COLOR)  # Unicode 路径安全
h0, w0 = img.shape[:2]
size = 640
r = min(size / h0, size / w0)
nh, nw = round(h0 * r), round(w0 * r)
resized = cv2.resize(img, (nw, nh))
canvas = np.full((size, size, 3), 114, dtype=np.uint8)
dh, dw = (size - nh) // 2, (size - nw) // 2
canvas[dh:dh + nh, dw:dw + nw] = resized
blob = canvas[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
blob = blob[None]

# ---------- 3. 推理 ----------
outs = sess.run([out.name], {inp.name: blob})[0]   # [1, 29, 8400]
pred = outs[0]                                      # [29, 8400]
scores = pred[4:, :]                                # 25 类得分
cls_ids = scores.argmax(0)
max_scores = scores.max(0)
print(f"输出张量: {outs.shape}  (4 个框坐标 + {scores.shape[0]} 类得分, {pred.shape[1]} 个候选)")

# ---------- 4. 简单解码 (不依赖 NMS, 仅验证) ----------
dets = []
for i in range(pred.shape[1]):
    if max_scores[i] >= 0.25:
        cx, cy, bw, bh = pred[:4, i]
        x1, y1 = (cx - bw / 2 - dw) / r, (cy - bh / 2 - dh) / r
        x2, y2 = (cx + bw / 2 - dw) / r, (cy + bh / 2 - dh) / r
        dets.append((int(cls_ids[i]), float(max_scores[i]), x1, y1, x2, y2))
dets.sort(key=lambda d: -d[1])
print(f"图片: {Path(img_path).name}  ({w0}x{h0})")
print(f"检测到 {len(dets)} 个目标 (conf>=0.25):")
for cid, conf, x1, y1, x2, y2 in dets[:10]:
    print(f"  class {cid:2d}  conf={conf:.3f}  box=({x1:.0f},{y1:.0f},{x2:.0f},{y2:.0f})")
