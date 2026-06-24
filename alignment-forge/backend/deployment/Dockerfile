# Use official lightweight Python image
FROM python:3.10-slim

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PORT=8000

# Set workspace directory
WORKDIR /app

# Install system dependencies needed for compiling certain packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy dependency requirements first for better cache layers
COPY requirements.txt /app/requirements.txt

# Install python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy backend files
COPY backend /app/backend

# Expose API port
EXPOSE 8000

# Run FastAPI serving server using Uvicorn
CMD ["uvicorn", "backend.deployment.api:app", "--host", "0.0.0.0", "--port", "8000"]
