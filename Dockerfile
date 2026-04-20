FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY self_pruning_case_study.py .

CMD ["python", "self_pruning_case_study.py", "--epochs", "1", "--lambdas", "1e-6,1e-5,1e-4", "--output-dir", "/app/artifacts"]
