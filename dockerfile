FROM python:3.9-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

RUN mkdir -p /app/output /app/logs /app/data

ENV PYTHONUNBUFFERED=1

CMD ["python", "feature_pipeline.py"]