FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && useradd --create-home appuser && mkdir /app/data && chown appuser /app/data
COPY app.py model.py retrieval.py ./
COPY static static
USER appuser
EXPOSE 8002
CMD ["uvicorn","app:app","--host","0.0.0.0","--port","8002"]
