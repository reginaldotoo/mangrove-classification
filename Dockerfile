FROM python:3.11-slim

WORKDIR /app

# rasterio and geopandas wheels bundle GDAL; libexpat1 is the one system library they expect on slim images
RUN apt-get update && apt-get install -y --no-install-recommends libexpat1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY classify_mangroves.py config.yaml ./

# Mount your data folder at /data (see config.yaml for the expected layout)
CMD ["python", "classify_mangroves.py", "--config", "config.yaml"]
