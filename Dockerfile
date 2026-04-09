FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY pyproject.toml .
COPY rubric/ rubric/
COPY catalogs/ catalogs/
COPY api/ api/

RUN pip install --no-cache-dir -e .
RUN pip install --no-cache-dir fastapi uvicorn[standard] python-multipart

# Create data directories
RUN mkdir -p api/data/uploads api/data/outputs

EXPOSE 8002

CMD ["uvicorn", "api.server:app", "--host", "0.0.0.0", "--port", "8002"]

