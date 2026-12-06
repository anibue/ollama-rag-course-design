FROM python:3.10-slim

WORKDIR /app

COPY pyproject.toml ./
COPY src/ ./src/
COPY app.py ./

RUN pip install --no-cache-dir .

EXPOSE 8501

CMD ["streamlit", "run", "app.py", "--server.address", "0.0.0.0"]
