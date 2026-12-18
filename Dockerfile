FROM python:3.12-slim
WORKDIR /opt/forge
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py index.html ./
ENV FORGE_DB=/data/forge.db
RUN mkdir /data && chown 10001 /data
USER 10001
EXPOSE 8790
CMD ["python","-m","uvicorn","app:app","--host","0.0.0.0","--port","8790"]
