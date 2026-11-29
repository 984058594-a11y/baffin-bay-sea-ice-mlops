FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src/ ./src/
COPY artifacts/v3/selected_model.joblib ./artifacts/v3/selected_model.joblib
ENV PYTHONPATH=/app/src
ENV BAFFIN_SELECTED_MODEL_PATH=/app/artifacts/v3/selected_model.joblib
EXPOSE 8000
CMD ["uvicorn", "baffin.selected_api:app", "--host", "0.0.0.0", "--port", "8000"]
