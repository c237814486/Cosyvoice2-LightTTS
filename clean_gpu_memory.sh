#!/bin/bash

# 简单的 GPU 显存清理脚本
echo "开始清理 GPU 显存..."

# 1. 检查 GPU 设备占用情况
echo "检查 GPU 设备占用:"
fuser -v /dev/nvidia* 2>/dev/null || echo "未发现占用"

# 2. 杀死所有占用 GPU 设备的进程
echo "清理占用进程..."
for device in /dev/nvidia*; do
    if [ -c "$device" ]; then
        echo "清理设备: $device"
        fuser -k "$device" 2>/dev/null || true
    fi
done

# 3. 短暂等待
sleep 2

# 4. 再次检查清理结果
echo "清理后状态:"
if fuser -v /dev/nvidia* 2>/dev/null; then
    echo "仍有进程占用，尝试强制清理..."
    # 强制杀死所有相关进程
    pkill -f "python.*nvidia" 2>/dev/null || true
    pkill -f "light_tts" 2>/dev/null || true
else
    echo "GPU 设备已释放"
fi

# 5. 显示 GPU 状态
echo "最终 GPU 状态:"
nvidia-smi --query-gpu=memory.used,memory.total --format=csv

echo "清理完成!"