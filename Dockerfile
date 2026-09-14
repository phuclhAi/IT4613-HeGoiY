# Docker image cho demo Streamlit của Hệ gợi ý sản phẩm (Hybrid NeuMF).
# Chỉ đóng gói những gì demo cần chạy — không bao gồm dữ liệu review thô,
# notebook, hay các thư viện chỉ dùng lúc training (datasets, sentence-transformers,...).
FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

# Cài torch bản CPU-only riêng để tránh kéo theo các thư viện CUDA nặng
# (không cần GPU cho việc inference của demo).
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements-demo.txt .
RUN pip install --no-cache-dir -r requirements-demo.txt

# Code
COPY src/ src/
COPY demo/ demo/

# Dữ liệu & model cần cho demo (category Video_Games)
COPY data/processed/ data/processed/
COPY data/raw/meta_Video_Games.parquet data/raw/meta_Video_Games.parquet
COPY checkpoints/ checkpoints/

EXPOSE 8501

HEALTHCHECK CMD curl --fail http://localhost:8501/_stcore/health || exit 1

ENTRYPOINT ["streamlit", "run", "demo/app.py", "--server.address=0.0.0.0", "--server.port=8501"]
