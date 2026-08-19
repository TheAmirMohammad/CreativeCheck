FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.5 /uv /usr/local/bin/uv
# tesseract powers the optional disallowed-claims (OCR) check; without it the verdict reports it skipped
RUN apt-get update && apt-get install -y --no-install-recommends tesseract-ocr libgomp1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml README.md ./
COPY creativecheck ./creativecheck
RUN uv pip install --system --no-cache .
COPY models ./models
COPY policies ./policies
ENV CC_MODEL_PATH=/app/models/creativecheck-v1.onnx CC_POLICIES_DIR=/app/policies
EXPOSE 8000
CMD ["uvicorn", "creativecheck.api:app_factory", "--factory", "--host", "0.0.0.0", "--port", "8000"]
