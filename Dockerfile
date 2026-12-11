FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY edgeforge ./edgeforge
RUN python -m pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && python -m pip install --no-cache-dir ".[cpu,demo]"
ENTRYPOINT ["edgeforge"]
CMD ["doctor"]
