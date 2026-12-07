# TarMass app: Ubuntu 24.04, Python 3.12. TORCH_INDEX chooses the torch build (docker-compose.yml): CPU-only, or CUDA
# 12.1 (the wheels bring the CUDA libraries, the GPU is used through the NVIDIA Container Toolkit, driver >= 530).
# The code and the models are not in the image, the repository is mounted at /tarmass.
FROM ubuntu:24.04 AS build
ARG DEBIAN_FRONTEND=noninteractive
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu

RUN apt-get update && \
    apt-get install -y --no-install-recommends python3 python3-venv python3-dev build-essential && \
    rm -rf /var/lib/apt/lists/* && \
    python3 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.txt .
# Left out of the image: cx_Freeze (builds the executable), polars (the training plots of Ultralytics only), the
# libraries of the headless OpenCV (EasyOCR installs it, but the cv2 of opencv-python is the one used), the tests of
# the packages and the C++ headers and test programs of torch
RUN pip install --no-cache-dir --upgrade pip && \
    grep -v '^cx-Freeze' requirements.txt > requirements-app.txt && \
    pip install --no-cache-dir ${TORCH_INDEX:+--extra-index-url $TORCH_INDEX} -r requirements-app.txt && \
    pip install --no-cache-dir pytest==8.3.4 && \
    pip uninstall -y polars polars-runtime-32 && \
    cd /opt/venv/lib/python3.12/site-packages && \
    rm -rf opencv_python_headless.libs torch/include torch/test torch/bin/protoc* torch/bin/test_* && \
    find . -type d -name tests -prune -exec rm -rf {} +

# The user manual (mkdocs.yml), shown by Help > User manual; a manual built in the mounted repository (build/manual)
# is shown instead, so a change of the manual is seen without building the image again
FROM build AS manual
COPY docs/requirements.txt docs/requirements.txt
RUN python3 -m venv /opt/docs && /opt/docs/bin/pip install --no-cache-dir -r docs/requirements.txt
COPY mkdocs.yml .
COPY docs/hooks.py docs/hooks.py
COPY docs/manual docs/manual
COPY src/version.py src/version.py
RUN NO_MKDOCS_2_WARNING=1 /opt/docs/bin/mkdocs build --strict --site-dir /opt/manual

FROM ubuntu:24.04
ARG DEBIAN_FRONTEND=noninteractive
WORKDIR /tarmass/src

RUN apt-get update && \
    apt-get install -y --no-install-recommends python3 ca-certificates unzip xvfb xauth \
    libgl1 libegl1 libglib2.0-0t64 libfontconfig1 libdbus-1-3 libnss3 libxcomposite1 libxdamage1 libxrandr2 \
    libxtst6 libxi6 libxkbcommon0 libxkbcommon-x11-0 libxcb-icccm4 libxcb-image0 libxcb-keysyms1 \
    libxcb-randr0 libxcb-render-util0 libxcb-shape0 libxcb-xinerama0 libxcb-xfixes0 libxcb-xkb1 \
    libxshmfence1 libxkbfile1 libxfixes3 libgssapi-krb5-2 libasound2t64 && \
    rm -rf /var/lib/apt/lists/*

COPY --from=build /opt/venv /opt/venv
# EASYOCR_MODULE_PATH: not in /root, the container runs as the user of the host
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH="/tarmass/src" \
    EASYOCR_MODULE_PATH=/opt/easyocr \
    QTWEBENGINE_DISABLE_SANDBOX=1 \
    YOLO_CONFIG_DIR=/tmp/Ultralytics

# OCR models of the scale detector, so the app works offline; the imports check that nothing needed was left out above
RUN python -c "import easyocr; easyocr.Reader(['en'], gpu=False)" && \
    python -c "import cv2, torch, torchvision, ultralytics, onnxruntime, scipy, pandas, seaborn, pycocotools, fpdf" && \
    chmod -R a+rX /opt/easyocr && rm -rf /tmp/*

# last: a change of the manual does not repeat the steps above
COPY --from=manual /opt/manual /opt/manual

CMD ["python", "run_gui_app.py"]
