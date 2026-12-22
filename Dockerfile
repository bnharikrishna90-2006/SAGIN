FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

COPY pyproject.toml requirements.txt README.md LICENSE ./
COPY configs ./configs
COPY src ./src
COPY scripts ./scripts
COPY tests ./tests

RUN pip install --no-cache-dir -r requirements.txt pytest && \
    pip install --no-cache-dir --no-deps -e .

CMD ["python", "scripts/run_demo.py"]
