"""推理时间测量: 单帧 640/1280 的 CPU 耗时 + 10k x 10k 分块推理推算"""
import time
import numpy as np
import cv2
from pathlib import Path
from ultralytics import YOLO

MODEL = r"D:\Competition\Challenge\weights\best.pt"
IMG_DIR = r"D:\Competition\Challenge\数据集\test\images"
IMG = 640


def measure(size, n=8):
    model = YOLO(MODEL)
    imgs = sorted(Path(IMG_DIR).glob("*.*"))[:3]
    # warmup
    for p in imgs:
        model(str(p), imgsz=size, conf=0.25, verbose=False)
    times = []
    for _ in range(n):
        p = imgs[_ % len(imgs)]
        t0 = time.time()
        model(str(p), imgsz=size, conf=0.25, verbose=False)
        times.append(time.time() - t0)
    times = np.array(times)
    return times


for size in (640, 1280):
    ts = measure(size)
    print(f"imgsz={size}: 单帧(含预处理)={ts.mean()*1000:.0f}ms  (min {ts.min()*1000:.0f}, max {ts.max()*1000:.0f})")

# ---- 10k x 10k 分块推算 ----
N = 10000
print(f"\n--- {N}x{N} 图像分块推理推算 (单帧耗时取上面数值) ---")
for tile in (640, 1024, 1280):
    stride = tile  # 无重叠; 若加 20% 重叠, 块数会略增
    steps = int(np.ceil((N - tile) / stride)) + 1
    tiles = steps * steps
    print(f"  tile={tile} (stride={stride}): {steps}x{steps}={tiles} 块")
    for size, t in [(640, None), (1280, None)]:
        pass

import numpy as np
# 用测得的平均单帧时间 (以 640 为例)
import subprocess
print("\n说明: 这里用 640 单帧耗时估算; 每块是 640x640 推理。")
