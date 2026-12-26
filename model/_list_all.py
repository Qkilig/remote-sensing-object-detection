import os, yaml, csv
d = r'D:\Kilig\PycharmProjects\PythonProject23\model\model'
for x in sorted(os.listdir(d)):
    p = os.path.join(d, x)
    if not os.path.isdir(p) or not x.startswith('weights'):
        continue
    argf = os.path.join(p, 'args.yaml')
    resf = os.path.join(p, 'results.csv')
    if not os.path.exists(argf) or not os.path.exists(resf):
        continue
    with open(argf, encoding='utf-8') as f:
        a = yaml.safe_load(f)
    rows = list(csv.DictReader(open(resf)))
    model_path = a.get('model', '')
    model_type = os.path.splitext(os.path.basename(model_path))[0]
    m95 = max(float(r['metrics/mAP50-95(B)']) for r in rows)
    ep = len(rows)
    m50 = max(float(r['metrics/mAP50(B)']) for r in rows)
    print(f'{x:30s} model={model_type:10s} epochs={ep:3d} mAP50={m50:.4f} mAP50-95={m95:.4f}')
