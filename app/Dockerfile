# =============================================================================
# Stage 1 – builder
# Install Python dependencies into an isolated prefix so the runtime stage
# only needs to copy the compiled wheels, keeping the final image lean.
# =============================================================================
FROM python:3.11-slim AS builder

# Install OS-level build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        gcc \
        libffi-dev \
        libssl-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build

# Copy only the dependency manifest first to exploit layer caching
COPY app/requirements.txt .

# Install into a user-local prefix so we can copy the whole tree cleanly
RUN pip install --upgrade pip \
    && pip install --prefix=/install --no-cache-dir -r requirements.txt


# =============================================================================
# Stage 2 – runtime
# Minimal image that only contains the installed packages and application code.
# =============================================================================
FROM python:3.11-slim AS runtime

# Non-root user for security
RUN groupadd --gid 1001 appuser \
    && useradd  --uid 1001 --gid 1001 --no-create-home appuser

WORKDIR /app

# Copy installed Python packages from builder
COPY --from=builder /install /usr/local

# Copy application source
COPY app/app.py .
COPY src/train_forecast.py .
COPY app/requirements.txt .

# Create writable directories for artifacts and logs
RUN mkdir -p /app/artifacts /app/logs \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 5000

# Health-check: probe the /health endpoint every 30 s, timeout 5 s
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:5000/health')" \
    || exit 1

# Copy gunicorn config (optional – falls back to defaults if absent)
COPY --chown=appuser:appuser app/gunicorn.conf.py /app/gunicorn.conf.py

CMD ["gunicorn", "--config", "/app/gunicorn.conf.py", "app:app"]
