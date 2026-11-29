FROM python:3.11-slim

WORKDIR /app

RUN useradd -m -u 1000 quantuser

COPY requirements.txt pyproject.toml README.md LICENSE ./
COPY ledger/ ./ledger/
COPY api/ ./api/
COPY sandbox/ ./sandbox/
COPY core_math/ ./core_math/
COPY data/ ./data/
COPY agents/ ./agents/
COPY cli/ ./cli/
COPY configs/ ./configs/
COPY tests/ ./tests/

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt && \
    pip install --no-cache-dir -e . && \
    pytest -v

USER quantuser

ENTRYPOINT ["quantagents"]
CMD ["run", "--config", "configs/default.yaml"]
