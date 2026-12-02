FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && pip check
COPY diabetes diabetes
COPY data data
COPY app app
RUN useradd --create-home appuser && mkdir artifacts && chown appuser artifacts
USER appuser
RUN python -m diabetes.train
EXPOSE 8501
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health',timeout=3)"
CMD ["streamlit","run","app/app.py","--server.address=0.0.0.0","--server.headless=true"]
