
FROM python:3.12-slim

WORKDIR /app

COPY pipelines/requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY pipelines/ ./pipelines/
COPY params.yaml .

# Intégrer le dataset des ventes dans l'image
COPY data/raw/Sales_MLOps_Synthetic_2020_2022.xlsx ./data/raw/Sales_MLOps_Synthetic_2020_2022.xlsx

ENV PYTHONUNBUFFERED=1

CMD ["python", "-m", "pipelines.stage"]
