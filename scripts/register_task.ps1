# Crée la tâche planifiée Windows équivalente au cron Linux :
# réentraînement du modèle chaque lundi à 03h00, journalisé dans logs\retrain.log.
#
# Exécution (une seule fois) :
#   powershell -ExecutionPolicy Bypass -File scripts\register_task.ps1
# Suppression :
#   schtasks /Delete /TN "SocialMetrics_Retrain" /F

$ProjectDir = Split-Path -Parent $PSScriptRoot
$LogDir = Join-Path $ProjectDir "logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

$Command = "cd /d ""$ProjectDir"" && python scripts\train.py >> logs\retrain.log 2>&1"

schtasks /Create /F `
    /TN "SocialMetrics_Retrain" `
    /SC WEEKLY /D MON /ST 03:00 `
    /TR "cmd /c `"$Command`""

Write-Host "Tâche planifiée 'SocialMetrics_Retrain' créée (chaque lundi à 03h00)."
