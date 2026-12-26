param(
    [Parameter(Mandatory = $true)][string]$Weights,
    [string]$Name = "",
    [ValidateSet("test", "val")][string]$Split = "test",
    [string]$Log = "D:\Kilig\PycharmProjects\PythonProject23\model\eval_log.txt"
)

# 对任意权重一次性跑两件事:
#   (1) 测试集/验证集精确指标 (P / R / mAP50 / mAP75 / mAP50-95 / 每类明细)
#   (2) 比赛加权得分 (Recall 3/7 + 误检率 3/7 + 推理时间 1/7, 自动扫描最优 conf)
# 所有输出落盘到日志, 避免终端缓冲区截断丢结果
#
# 用法 (在仓库根目录):
#   powershell -ExecutionPolicy Bypass -File model\run_eval_and_score.ps1 -Weights "D:\...\best.pt"
#   powershell -ExecutionPolicy Bypass -File model\run_eval_and_score.ps1 -Weights "D:\...\best.pt" -Name "expand" -Split val -Log "D:\...\my_log.txt"

$ErrorActionPreference = "Continue"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

Set-Location "D:\Kilig\PycharmProjects\PythonProject23"

if (-not (Test-Path $Weights)) { throw "weights not found: $Weights" }
if ($Name -eq "") { $Name = [IO.Path]::GetFileNameWithoutExtension($Weights) }

Remove-Item $Log -ErrorAction SilentlyContinue
"weights : $Weights" | Out-File -FilePath $Log -Encoding utf8
"name    : $Name" | Out-File -FilePath $Log -Encoding utf8 -Append
"sha256  : $((Get-FileHash $Weights).Hash)" | Out-File -FilePath $Log -Encoding utf8 -Append
"started : $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" | Out-File -FilePath $Log -Encoding utf8 -Append

"########## [$Name] METRICS ($Split) ##########" | Out-File -FilePath $Log -Encoding utf8 -Append
python model\eval_metrics.py --model "$Weights" --split $Split 2>&1 | Out-File -FilePath $Log -Encoding utf8 -Append

"########## [$Name] COMPETITION SCORE ##########" | Out-File -FilePath $Log -Encoding utf8 -Append
python model\competition_score.py --weights "$Weights" --name "$Name" 2>&1 | Out-File -FilePath $Log -Encoding utf8 -Append

"########## ALL DONE ##########" | Out-File -FilePath $Log -Encoding utf8 -Append

# 打印到屏幕 (过滤掉 ultralytics 的重复表头噪声)
Get-Content $Log -Encoding UTF8 | Where-Object { $_ -notmatch "Class     Images" -and $_.Trim() -ne "" }
