# TarMass app: Ubuntu 24.04, Python 3.12, torch with CUDA 12.1 (the wheels bring the CUDA libraries, the GPU is used
# through the NVIDIA Container Toolkit, driver >= 530). A smaller, CPU-only image:
#   docker compose build --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cpu
FROM ubuntu:24.04 AS build
ARG DEBIAN_FRONTEND=noninteractive
ARG TORCH_INDEX=https://download.pytorch.org/whl/cu121

RUN apt-get update && \
    apt-get install -y --no-install-recommends python3 python3-venv python3-dev build-essential && \
    rm -rf /var/lib/apt/lists/* && \
    python3 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir ${TORCH_INDEX:+--extra-index-url $TORCH_INDEX} -r requirements.txt && \
    pip install --no-cache-dir pytest==8.3.4

FROM ubuntu:24.04
ARG DEBIAN_FRONTEND=noninteractive
WORKDIR /tarmass

RUN apt-get update && \
    apt-get install -y --no-install-recommends python3 ca-certificates unzip xvfb xauth \
    libgl1 libegl1 libglib2.0-0t64 libfontconfig1 libdbus-1-3 libnss3 libxcomposite1 libxdamage1 libxrandr2 \
    libxtst6 libxi6 libxkbcommon0 libxkbcommon-x11-0 libxcb-icccm4 libxcb-image0 libxcb-keysyms1 \
    libxcb-randr0 libxcb-render-util0 libxcb-shape0 libxcb-xinerama0 libxcb-xfixes0 libxcb-xkb1 \
    libxshmfence1 libxkbfile1 libxfixes3 libgssapi-krb5-2 libasound2t64 && \
    rm -rf /var/lib/apt/lists/*

COPY --from=build /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH="/tarmass/src" \
    QTWEBENGINE_DISABLE_SANDBOX=1 \
    YOLO_CONFIG_DIR=/tmp/Ultralytics

# OCR models of the scale detector, so the app works offline
RUN python -c "import easyocr; easyocr.Reader(['en'], gpu=False)"

CMD ["bash"]
