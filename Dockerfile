FROM pytorch/pytorch:2.0.1-cuda11.7-cudnn8-runtime
WORKDIR /app

# numpy<2 required: torch 2.0.1 was compiled against numpy 1.x
RUN pip3 --no-cache-dir install \
    "numpy<2" \
    librosa==0.10.0 \
    auraloss==0.4.0 \
    tensorboard==2.11.0 \
    soundfile==0.12.1 \
    safetensors==0.4.5

COPY core/ ./core/

ENTRYPOINT ["python3", "-u", "-m", "core"]
