FROM python:3.11-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY mlops_lab ./mlops_lab
COPY models ./models
COPY data ./data
COPY views ./views
COPY .streamlit ./.streamlit
COPY Home.py .

RUN useradd --create-home student
USER student

EXPOSE 8501
HEALTHCHECK --interval=10s --timeout=5s --start-period=20s --retries=5 \
  CMD python -c "import os, urllib.request as u; u.urlopen(f'http://localhost:{os.getenv(\"PORT\", \"8501\")}/_stcore/health')"

CMD ["sh", "-c", "exec streamlit run Home.py --server.address=0.0.0.0 --server.port=${PORT:-8501} --server.headless=true"]
