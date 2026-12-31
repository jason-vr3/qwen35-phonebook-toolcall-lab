# Qwen3.5-2B 企业通讯录多维查询与语音 ASR 容错微调实战

> **从零基础练手大模型微调（Colab LoRA $\rightarrow$ GGUF）到 `2GB` 极低显存老显卡（Ubuntu Server + Quadro P620）100% 准确率私有化部署的完整工程与复盘笔记。**

👉 **新手必读完整教程与实战复盘手册**：**[TRAINING_GUIDE.md](./TRAINING_GUIDE.md)**（涵盖微调核心概念大白话解读、双 API 协同原理、Colab 逐步操作、Loss 曲线诊断、主流推理框架兼容评估及进阶强化学习路线）。

---

## 一、 为什么做这个项目？（核心架构设计）

在企业内部通讯录（2,000+ 人规模）或语音电话总机（Asterisk / ASR + TTS）客服场景中，直接把几千个真实手机号“死记硬背”训进大模型权重会导致严重的**数字幻觉（串号、错一位数字）**且无法动态更新。

本项目采用工业界标准的 **“微调小模型做多维语义理解大脑 + 本地多音字/方言索引库做精确查表”** 双 API 架构，全部遵循 **100% OpenAI / `Qwen3.5` 原生标准 `Tool Calling`（函数工具调用）规范**：

- **全维度自由询问**：
  - 正向查人：全名、名字中的一两个字、复姓、同音异字并列展示（如 `王涛 / 王韬` 均带部门返回）、原表重名后缀转换（`陈静一` $\rightarrow$ `陈静1`）、一句话同时查两个人（并行双 `tool_calls`）；
  - 反向查号：完整 11 位手机号反查人名与部门、**手机号后四位/尾号反查**、**中间几位数字/开头号段查询**、以及 **“部门 + 姓氏 + 尾号”三维组合查询**；
  - 原生多轮对话消歧：第一轮匹配人数过多（默认单次最多播报前 3 条并提示总人数）时，第二轮直接说“调度中心那个”或“尾号 8001 那位”即可精准锁定。
- **针对语音 ASR 的深度容错**：
  - **微调模型层**：自动剥离职场称呼（`老张/小孙/陈工/李主任`），自动将部门口语简称与 ASR 同音错词归正为标准部门名（如 `无限中心` $\rightarrow$ `无线技术中心`、`崭新中心` $\rightarrow$ `创新能力中心`、`叶财中心` $\rightarrow$ `业财管理中心`），并将语音数字与叠字读法（`幺/洞/拐`、`双八`、`三个八零`、`四个八`）还原为阿拉伯数字；
  - **本地检索引擎层**：内置中文多音姓氏（如广东常见姓氏 `区=ou/qu`、`覃`、`曾`、`查`、`缪`）与南方普通话模糊音索引（平翘舌 `z/zh, c/ch, s/sh`、前后鼻音 `in/ing, en/eng, an/ang` 归一）。
- **极致低配硬件私有化运行**：
  - 微调 `Qwen3.5-2B` 语言主干全部注意力层与 **Gated DeltaNet** 线性层，导出时自动剔除多模态视觉权重（`mmproj`），生成纯文本 `Q4_K_M` GGUF（仅 `~1.28 GB`），配合 Ollama 原生 `RENDERER/PARSER qwen3.5` 常驻运行于 **2GB 显存显卡（NVIDIA Quadro P620）+ Ubuntu Server**。

---

## 二、 工程目录结构

```text
├── TRAINING_GUIDE.md                # 大模型微调从零到一完整学习指南与实战复盘实录
├── requirements.txt                 # Python 轻量依赖清单
├── data/
│   ├── contacts_sample.csv          # 100% 脱敏的 30 人多特征示例通讯录（含同音异字、1/2/A后缀、多音姓氏）
│   └── sample_train_sft_preview.jsonl # 标准 OpenAI Tool Calling 微调数据格式预览样本（9 条）
├── scripts/
│   ├── 1_build_db.py                # 将 .xlsx / .csv 通讯录导入本地 SQLite 并构建多音字与南方模糊音索引
│   └── 2_generate_sft_data.py       # 合成 3600 条脱敏标准 Tool Calling 多维 + ASR 容错微调数据集
├── colab/
│   └── Qwen3_Phonebook_Finetune_Colab.ipynb  # Google Colab 一键 LoRA 微调 Qwen3.5-2B 并导出 GGUF 笔记本
├── deploy/
│   ├── Modelfile                    # 专为 2GB 显存调优并绑定原生 qwen3.5 工具解析器的 Ollama 配置
│   └── ubuntu_setup.sh              # Ubuntu Server 一键环境配置、Ollama 显存调优与 systemd 自启脚本
└── app/
    ├── prompts.py                   # 训练与推理严格统一的 System Prompt、OpenAI Tools 定义与零依赖表格读取器
    ├── db_search.py                 # SQLite 6 维联合检索 + 多音姓氏/南方模糊音 + 同音带部门并列召回引擎
    └── server.py                    # FastAPI 业务总控 API + 零外部依赖离线网页端 + 号码零幻觉硬校验
```

> **隐私安全设计**：`.gitignore` 已默认排除所有真实 `.xlsx/.xls` 表格、本地 `contacts.db`、私有部门别名 `local_dept_aliases.json` 以及完整训练产物，确保私有通讯录绝不被提交至代码仓库。

---

## 三、 四步快速上手

### 第 1 步：生成脱敏微调数据集（本地执行）
```bash
python -m venv .venv
# Windows: .\.venv\Scripts\pip install -r requirements.txt
# Linux/macOS: ./.venv/bin/pip install -r requirements.txt

# 1. 使用示例表格（或你自己的 .xlsx 表格）构建本地拼音/方言索引库
python scripts/1_build_db.py --input data/contacts_sample.csv

# 2. 自动合成 3600 条（3350 训练 + 250 验证）标准 Tool Calling 微调数据（所有号码 100% 随机合成防泄露）
python scripts/2_generate_sft_data.py --input data/contacts_sample.csv --num-samples 3600
```
*(如需添加企业专属部门口语简称，可在 `data/local_dept_aliases.json` 中按 `{"标准部门名": ["简称1", "ASR错词2"]}` 格式配置，脚本会自动融合且不会被 Git 追踪。)*

### 第 2 步：在 Google Colab 云端微调并导出 `.gguf`
1. 打开 [Google Colab](https://colab.research.google.com/)，上传 `colab/Qwen3_Phonebook_Finetune_Colab.ipynb`；
2. 切换运行时硬件加速器为 GPU（`L4` 或 `T4`），按顺序运行 1~7 步（第 2 步授权 Google Drive 并上传生成的 `data/train_sft.jsonl` 与 `data/val_sft.jsonl`）；
3. 训练完成后，从 Google Drive 下载自动导出的 `Qwen3.5-2B-Phonebook-Q4_K_M.gguf`（`~1.28 GB`），放入本地或服务器的 `deploy/` 目录。

### 第 3 步：部署至 Ubuntu Server（推荐 Docker Compose 一键部署，或原生脚本部署）

#### 方式 A：Docker Compose 一键容器化部署（最省心，宿主机零污染）
> **避坑亮点**：`llama.cpp` 官方预编译镜像默认移除了 Pascal 老显卡 `sm_61` 架构（会导致 P620 静默退回纯 CPU）。本仓库内置了 `deploy/Dockerfile.llamacpp` 多阶段构建配置，自动以 `CUDA 12.4 + CMAKE_CUDA_ARCHITECTURES=61` 编译专属 GPU 加速容器，并自动联动 Python 客服后端。

1. 确保宿主机已安装 NVIDIA 显卡驱动、`Docker` 及 `nvidia-container-toolkit`；
2. 将 `Qwen3.5-2B-Phonebook-Q4_K_M.gguf` 放入 `./deploy/`，将你的 `.xlsx` 通讯录放入 `./data/`；
3. 一键构建并后台启动全部服务：
   ```bash
   docker compose up -d --build
   # 查看 GPU 加载与服务日志
   docker compose logs -f
   ```
   *(注：以后替换 `./data/` 下的 `.xlsx` 表格后，只需执行 `docker compose restart phonebook-ai` 即自动重新建库生效！若 2GB 显存余量微紧，可执行 `GPU_LAYERS=20 docker compose up -d` 自由调节显卡层数。)*

#### 方式 B：宿主机原生脚本部署
```bash
sed -i 's/\r$//' deploy/ubuntu_setup.sh
chmod +x deploy/ubuntu_setup.sh
./deploy/ubuntu_setup.sh data/contacts_sample.csv
```

### 第 4 步：访问离线网页客服或调用标准 HTTP API
- **浏览器离线对话页**：访问 `http://<服务器IP>:8000`（内置“极速单次推理”开关）；
- **业务 HTTP API 调用**（方便对接 Asterisk / 语音 ASR+TTS / 企业微信 / 钉钉）：
  ```bash
  curl -X POST http://127.0.0.1:8000/api/chat \
    -H "Content-Type: application/json" \
    -d '{"message": "帮我查下热线中心尾号三个八零是谁的电话", "fast_reply_mode": false}'
  ```
- **日常更新通讯录（无需重训模型）**：
  ```bash
  .venv/bin/python scripts/1_build_db.py --input data/你的最新通讯录.xlsx
  ```
