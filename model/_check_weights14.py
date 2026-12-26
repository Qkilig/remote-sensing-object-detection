import os, csv, yaml
p = r'D:\Kilig\PycharmProjects\PythonProject23\model\model\weights14\results.csv'
with open(p) as f:
    rows = list(csv.DictReader(f))
print(f'epochs: {len(rows)}')
print(f'last: {rows[-1]["epoch"]} mAP50={rows[-1]["metrics/mAP50(B)"]} mAP50-95={rows[-1]["metrics/mAP50-95(B)"]}')
m95 = [float(r['metrics/mAP50-95(B)']) for r in rows]
mi = max(range(len(m95)), key=m95.__getitem__)
print(f'best mAP50-95: {m95[mi]:.4f} @ epoch {rows[mi]["epoch"]}')
# Check args
ap = os.path.join(os.path.dirname(p), 'args.yaml')
with open(ap) as f:
    a = yaml.safe_load(f)
print(f'model={a.get("model")}, patience={a.get("patience")}, close_mosaic={a.get("close_mosaic")}')
