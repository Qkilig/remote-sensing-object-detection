import csv, os

dirs = [
    r'D:\Kilig\PycharmProjects\PythonProject23\model\model\weights1',
    r'D:\Kilig\PycharmProjects\PythonProject23\model\model\weights13（yolov12s 未）',
    r'D:\Kilig\PycharmProjects\PythonProject23\model\model\weights14（yolo11s 未）',
]

for d in dirs:
    print(f'=== {os.path.basename(d)} ===')
    csv_path = os.path.join(d, 'results.csv')
    if os.path.exists(csv_path):
        with open(csv_path) as f:
            rows = list(csv.DictReader(f))
        name = os.path.basename(d)
        print(f'  总轮数: {len(rows)}')
        print(f'  最后epoch: {rows[-1]["epoch"]}')
        
        # 取args.yaml看模型名
        args_path = os.path.join(d, 'args.yaml')
        if os.path.exists(args_path):
            with open(args_path) as f:
                for line in f:
                    if 'model' in line:
                        print(f'  模型: {line.strip()}')
                        break
        
        last = rows[-1]
        print(f'  最终 mAP50: {last["metrics/mAP50(B)"]}, mAP50-95: {last["metrics/mAP50-95(B)"]}')
    else:
        print(f'  无 results.csv')
    
    w = os.path.join(d, 'weights')
    if os.path.isdir(w):
        files = [f for f in os.listdir(w) if f.endswith('.pt')]
        print(f'  weights/ 文件: {files}')
    print()
