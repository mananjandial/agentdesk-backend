# Use an official Python image
FROM python:3.12-slim

# Set work directory
WORKDIR /app

# Install system dependencies (for asyncpg / postgres, etc.)
RUN apt-get update && apt-get install -y \
    build-essential \
    libpq-dev \
 && rm -rf /var/lib/apt/lists/*

# Create a non-root user for security
RUN useradd -m appuser
USER appuser

# Copy requirement files first for better caching
COPY --chown=appuser:appuser requirements.txt ./requirements.txt

# Install Python dependencies
ENV PIP_NO_CACHE_DIR=1
RUN pip install --upgrade pip && pip install -r requirements.txt && pip install uvicorn

# Copy the rest of the app
COPY --chown=appuser:appuser . .

# Expose port
EXPOSE 8000

ENV PYTHONUNBUFFERED=1

# ❗ Run uvicorn directly (no gunicorn)
# CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

