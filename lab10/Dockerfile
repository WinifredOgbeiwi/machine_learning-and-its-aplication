# Optional container for the Lab 10 FastAPI service
FROM python:3.11-slim

WORKDIR /app
COPY lab10/requirements.txt /app/lab10/requirements.txt
RUN pip install --no-cache-dir torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r /app/lab10/requirements.txt

COPY lab08/results/baseline.pt /app/lab08/results/baseline.pt
COPY lab10 /app/lab10

ENV LAB10_MODEL_PATH=/app/lab08/results/baseline.pt
ENV PYTHONPATH=/app/lab10/src
EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000", "--app-dir", "/app/lab10/src"]
