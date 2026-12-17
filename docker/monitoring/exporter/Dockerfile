FROM dockerhub.timeweb.cloud/library/python:3.11-slim

WORKDIR /app

RUN pip install --no-cache-dir \
    clearml==2.4.1 \
    prometheus-client \
    requests \
    scikit-learn==1.2.2 \
    numpy==1.26.4

COPY exporter.py .

CMD ["python", "-u", "exporter.py"]