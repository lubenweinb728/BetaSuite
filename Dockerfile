FROM openvino/ubuntu22_runtime:2026.2.1

USER root
# Ubuntu's FFmpeg 4.4 could open Intel VAAPI but could not initialize QSV on the NAS.
RUN curl -fsSL --retry 3 \
        https://fra2.mirror.jellyfin.org/main/ffmpeg/ubuntu/latest-8.x/amd64/jellyfin-ffmpeg8_8.1.3-2-jammy_amd64.deb \
        -o /tmp/jellyfin-ffmpeg.deb \
    && echo '48ed3742040dda6ec1d0189a049366a851d4f9ea979a3b02b1ee0ef1758329c6  /tmp/jellyfin-ffmpeg.deb' | sha256sum -c - \
    && apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 /tmp/jellyfin-ffmpeg.deb \
    && rm -rf /var/lib/apt/lists/* /tmp/jellyfin-ffmpeg.deb \
    && python3 -m pip install --no-cache-dir --disable-pip-version-check \
        opencv-python-headless==4.11.0.86 onnxruntime==1.23.2 \
    && /usr/lib/jellyfin-ffmpeg/ffmpeg -version \
    && python3 -c "import cv2, openvino, onnxruntime"

ENV PATH=/usr/lib/jellyfin-ffmpeg:$PATH \
    LIBVA_DRIVERS_PATH=/usr/lib/jellyfin-ffmpeg/lib/dri \
    PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
USER openvino
WORKDIR /Workspace/BetaSuite-0.2.4
CMD ["python3", "-u", "betatv.py", "--all"]
