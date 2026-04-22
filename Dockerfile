
FROM python:3.11-slim
 
# system deps for faiss, lxml, pypdf
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*
 
WORKDIR /app
 
# install python deps first (cached layer)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
 
# download spacy model
RUN python -m spacy download en_core_web_sm
 
# copy source
COPY . .
 
# create dirs that are expected at runtime
RUN mkdir -p data/raw data/processed data/index eval
 
# default command — can be overridden in docker-compose
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
 