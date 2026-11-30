FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends wget libsndfile1 ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces run as user 1000
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/.cache/huggingface \
    PYTHONUNBUFFERED=1
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

# Model weights baked into the image so the first visitor doesn't wait for downloads
ARG DOWNLOAD_WEIGHTS=1
RUN if [ "$DOWNLOAD_WEIGHTS" = "1" ]; then \
      mkdir -p $HOME/panns_data && \
      wget -q -O "$HOME/panns_data/Cnn14_mAP=0.431.pth" "https://zenodo.org/records/3987831/files/Cnn14_mAP=0.431.pth?download=1" && \
      wget -q -O "$HOME/panns_data/class_labels_indices.csv" "https://zenodo.org/records/3987831/files/class_labels_indices.csv?download=1" && \
      python -c "from transformers import ASTFeatureExtractor, ASTForAudioClassification as M; c='MIT/ast-finetuned-audioset-10-10-0.4593'; ASTFeatureExtractor.from_pretrained(c); M.from_pretrained(c)"; \
    fi

COPY --chown=user . .

EXPOSE 7860
CMD ["python", "-m", "demo.app", "--host", "0.0.0.0", "--port", "7860", "--preload"]
