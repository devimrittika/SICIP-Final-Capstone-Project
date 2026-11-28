FROM python:3.9-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Install CPU-only PyTorch wheels first to keep image compact and fast
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir \
        streamlit>=1.36.0 \
        pillow>=10.0.0 \
        opencv-python-headless>=4.9.0 \
        numpy>=1.26.0 \
        pandas>=2.1.0 \
        matplotlib>=3.8.0 \
        PyYAML>=6.0.1

COPY configs/ ./configs/
COPY src/ ./src/
COPY app/ ./app/
COPY models/ ./models/

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')" || exit 1

CMD ["streamlit", "run", "app/app.py", "--server.port=8501", "--server.address=0.0.0.0"]
