FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

COPY app ./app
COPY scripts ./scripts

EXPOSE 8000

# 启动时自动检测 /app/data 下的 .xlsx 表格（若无则使用 contacts_sample.csv）构建最新拼音/方言索引库，然后启动 API
CMD ["sh", "-c", "XLSX_FILE=$(ls /app/data/*.xlsx 2>/dev/null | head -n 1); INPUT_FILE=${CONTACTS_FILE:-${XLSX_FILE:-/app/data/contacts_sample.csv}}; echo \"[Init] Indexing contacts from: $INPUT_FILE\"; python scripts/1_build_db.py --input \"$INPUT_FILE\" && exec uvicorn app.server:app --host 0.0.0.0 --port 8000"]
