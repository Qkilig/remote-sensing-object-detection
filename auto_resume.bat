@echo off
REM 自动续训脚本（供计划任务调用）
D:\anaconda\envs\yolo\python.exe -u D:\Kilig\PycharmProjects\PythonProject23\train_faster_rcnn.py --resume D:\Kilig\PycharmProjects\PythonProject23\model\faster_rcnn_rsp\checkpoint_epoch50.pth > D:\Kilig\PycharmProjects\PythonProject23\model\faster_rcnn_rsp\training_output8.txt 2> D:\Kilig\PycharmProjects\PythonProject23\model\faster_rcnn_rsp\training_error8.txt
