FROM python:3.12-slim
WORKDIR /app
# OpenCV, used by OCR, needs these system libraries.
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY devdocs devdocs
COPY documentation documentation
COPY main.py .
RUN useradd --create-home app && mkdir data model_cache && chown app data model_cache
USER app
EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
