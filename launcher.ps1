# ==========================================================
# 1. 设置 PYTHONPATH 环境变量 
# ==========================================================
$projectRoot = "D:\LeapFaith\Cosyvoice2-LightTTS"
$env:PYTHONPATH = "$projectRoot;$env:PYTHONPATH"
$env:CUDA_VISIBLE_DEVICES = "0"

Write-Host "Setting PYTHONPATH: $env:PYTHONPATH"

# ==========================================================
# 2. 运行 Python 命令
# PowerShell 可以使用反引号 ` 进行命令换行
# ==========================================================
python -m light_tts.server.api_server `
    --model_dir D:/LeapFaith/models/CosyVoice2-0.5B `
    --host 0.0.0.0 `
    --port 8089 `
    --bert_process_num 1 `
    --decode_process_num 1 `
    --max_req_input_len 1024 `
    --max_req_total_len 4096 `
    --encode_paral_num 1 `
    --gpt_paral_num 1 `
    --decode_paral_num 1 `
    --mode triton_flashdecoding