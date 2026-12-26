# 02_最终模型权重\expand_best.pt : test 集指标 + 比赛得分
# 用通配符解析中文目录, 输出全部落盘避免终端截断
$ErrorActionPreference = "Continue"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

$log = "D:\Kilig\PycharmProjects\PythonProject23\model\nbbox02_eval_log.txt"
Remove-Item $log -ErrorAction SilentlyContinue

$w = Get-Item "D:\Kilig\PycharmProjects\PythonProject23\model\weights (4)\weights\NBBOX*\02_*\expand_best.pt"
"weights: $($w.FullName)" | Out-File -FilePath $log -Encoding utf8
"sha256 : $((Get-FileHash $w.FullName).Hash)" | Out-File -FilePath $log -Encoding utf8 -Append

"########## EXPAND-02 : test ##########" | Out-File -FilePath $log -Encoding utf8 -Append
python model\eval_metrics.py --model "$($w.FullName)" --split test 2>&1 | Out-File -FilePath $log -Encoding utf8 -Append

"########## EXPAND-02 : competition ##########" | Out-File -FilePath $log -Encoding utf8 -Append
python model\competition_score.py --models "NBBOX-expand-02" 2>&1 | Out-File -FilePath $log -Encoding utf8 -Append

"########## ALL DONE ##########" | Out-File -FilePath $log -Encoding utf8 -Append
