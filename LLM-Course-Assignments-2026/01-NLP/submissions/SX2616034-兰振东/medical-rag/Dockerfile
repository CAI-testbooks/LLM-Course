FROM python:3.12-slim
WORKDIR /app
COPY . /app
RUN pip install --no-cache-dir -e '.[onnx]'
EXPOSE 8000
CMD ["python", "-m", "scripts.serve", "--config", "configs/local_llm.json", "--host", "0.0.0.0", "--port", "8000"]
