FROM python:3.12-slim

WORKDIR /app

# Install system dependencies if needed and upgrade pip
RUN pip install --no-cache-dir --upgrade pip

# Copy requirements and install before copying application code
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code, model, and application
COPY src/ ./src/
COPY models/ ./models/
COPY params.yaml .
COPY app/ ./app/

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
