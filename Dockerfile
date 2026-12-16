FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
WORKDIR /app
COPY requirements-study.txt ./
RUN pip install --no-cache-dir -r requirements-study.txt
COPY configs/ configs/
COPY src/ src/
COPY data/external/ data/external/
RUN mkdir -p results logs
CMD ["python", "-m", "src.study"]
