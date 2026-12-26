@echo off
REM Faster R-CNN + RSP 训练启动脚本
REM 用法:
REM   run_faster_rcnn.bat             从头训练
REM   run_faster_rcnn.bat resume      从最新检查点继续训练

set RESUME_FLAG=
if /I "%1"=="resume" set RESUME_FLAG=--resume model\faster_rcnn_rsp\checkpoint_epoch50.pth

echo ============================================
echo Faster R-CNN + RSP 遥感目标检测训练 (300轮+早停)
if "%RESUME_FLAG%"=="" (echo 模式: 从头训练) else (echo 模式: 断点续训)
echo ============================================

call D:\anaconda\envs\yolo\python.exe -u D:\Kilig\PycharmProjects\PythonProject23\train_faster_rcnn.py %RESUME_FLAG%

pause
