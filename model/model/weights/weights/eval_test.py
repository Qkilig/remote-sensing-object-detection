"""在 数据集/test 上评估 best.pt 的 mAP 指标"""
from ultralytics import YOLO

MODEL = r"D:\Competition\Challenge\weights\best.pt"
YAML = r"D:\Competition\Challenge\数据集\test\dataset_test.yaml"

m = YOLO(MODEL)
print(f"加载模型: {MODEL}")
print(f"评估数据: {YAML}")
print("开始评估测试集 (imgsz=640, conf=0.001, iou=0.7) ...")
r = m.val(data=YAML, split="val", imgsz=640, conf=0.001, iou=0.7,
          plots=False, verbose=True)
print("=" * 60)
print(f"mAP50-95 : {r.box.map:.4f}")
print(f"mAP50    : {r.box.map50:.4f}")
print(f"mAP75    : {r.box.map75:.4f}")
print("=" * 60)
