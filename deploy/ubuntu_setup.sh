#!/usr/bin/env bash
# ==============================================================================
# Ubuntu Server (Quadro P620 2GB + 16GB RAM) 一键私有化部署脚本
# 用法：
#   chmod +x deploy/ubuntu_setup.sh
#   ./deploy/ubuntu_setup.sh [你的通讯录文件路径，默认 data/contacts_sample.csv]
# ==============================================================================
set -e

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONTACTS_FILE="${1:-$PROJECT_DIR/data/contacts_sample.csv}"
GGUF_PATH="$PROJECT_DIR/deploy/Qwen3.5-2B-Phonebook-Q4_K_M.gguf"
MODEL_NAME="phonebook-qwen35"

echo "=== [1/5] 检查 NVIDIA Quadro P620 驱动状态 ==="
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv
else
    echo "[警告] 未检测到 nvidia-smi！如需启用 P620 GPU 加速，请先在 Ubuntu Server 执行："
    echo "       sudo apt update && sudo apt install -y nvidia-driver-550 && sudo reboot"
    echo "       (未装驱动时 Ollama 将自动回退使用 16G 内存 + CPU 运行)"
fi

echo "=== [2/5] 安装并针对 2GB 显存调优 Ollama 服务 ==="
if ! command -v ollama >/dev/null 2>&1; then
    curl -fsSL https://ollama.com/install.sh | sh
fi

# 针对 P620 2GB 显存的关键调优：
# - OLLAMA_NUM_PARALLEL=1      避免多并发槽位翻倍占用 KV Cache 显存
# - OLLAMA_MAX_LOADED_MODELS=1 保证显存只服务当前客服模型
# - OLLAMA_KEEP_ALIVE=-1       让模型永久常驻显存，杜绝 5 分钟闲置后首次提问卡顿
if [ -d /etc/systemd/system ]; then
    sudo mkdir -p /etc/systemd/system/ollama.service.d
    sudo tee /etc/systemd/system/ollama.service.d/p620-tuning.conf >/dev/null <<EOF
[Service]
Environment="OLLAMA_NUM_PARALLEL=1"
Environment="OLLAMA_MAX_LOADED_MODELS=1"
Environment="OLLAMA_KEEP_ALIVE=-1"
EOF
    sudo systemctl daemon-reload
    sudo systemctl enable --now ollama
    sudo systemctl restart ollama
    sleep 2
fi

echo "=== [3/5] 导入 GGUF 微调模型到 Ollama ==="
if [ -f "$GGUF_PATH" ]; then
    (cd "$PROJECT_DIR/deploy" && ollama create "$MODEL_NAME" -f Modelfile)
    echo "[成功] 已加载微调模型: $MODEL_NAME"
else
    echo "[提示] 未找到 $GGUF_PATH"
    echo "       如果你尚未完成 Colab 微调，可先拉取官方原版 qwen3:1.7b 测试链路："
    echo "       ollama pull qwen3:1.7b && OLLAMA_MODEL=qwen3:1.7b"
fi

echo "=== [4/5] 配置 Python 虚拟环境并构建 SQLite 通讯录库 ==="
sudo apt-get update -qq && sudo apt-get install -y -qq python3-venv python3-pip
python3 -m venv "$PROJECT_DIR/.venv"
"$PROJECT_DIR/.venv/bin/pip" install --upgrade pip -q
"$PROJECT_DIR/.venv/bin/pip" install -r "$PROJECT_DIR/requirements.txt" -q

"$PROJECT_DIR/.venv/bin/python" "$PROJECT_DIR/scripts/1_build_db.py" --input "$CONTACTS_FILE"

echo "=== [5/5] 注册 systemd 开机自启服务 (phonebook-ai.service) ==="
RUN_USER="$(whoami)"
sudo tee /etc/systemd/system/phonebook-ai.service >/dev/null <<EOF
[Unit]
Description=Private AI Phonebook Customer Service
After=network.target ollama.service

[Service]
Type=simple
User=${RUN_USER}
WorkingDirectory=${PROJECT_DIR}
Environment="OLLAMA_BASE_URL=http://127.0.0.1:11434"
Environment="OLLAMA_MODEL=${MODEL_NAME}"
ExecStart=${PROJECT_DIR}/.venv/bin/uvicorn app.server:app --host 0.0.0.0 --port 8000
Restart=always
RestartSec=3

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable --now phonebook-ai.service

SERVER_IP="$(hostname -I | awk '{print $1}')"
echo "=================================================================="
echo "部署完成！"
echo "1. 网页客服访问地址: http://${SERVER_IP}:8000"
echo "2. 查看 GPU 显存占用: ollama ps  或  nvidia-smi"
echo "3. 查看服务运行日志: sudo journalctl -u phonebook-ai -f"
echo "4. 更新通讯录表格后刷新数据库: "
echo "   $PROJECT_DIR/.venv/bin/python $PROJECT_DIR/scripts/1_build_db.py --input 你的新表格.xlsx"
echo "=================================================================="
