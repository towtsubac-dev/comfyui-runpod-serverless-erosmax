# syntax=docker/dockerfile:1
FROM ghcr.io/towtsubac-dev/comfyui-runpod-serverless-erosmax:hybrid-int8-all-43a35b1f791c5756668c25da3dd477d82f42cedb
WORKDIR /workspace
ENV EROS_HYBRID_VARIANT=prism-int8 HF_HUB_DOWNLOAD_TIMEOUT=120
# Leave the shared H3 runtime intact. The pinned PRISM weight is fetched
# by download_models.py on worker initialization and checked before use.
COPY --link handler.py download_models.py video_frame_r2.py video_720p.py /workspace/
ENTRYPOINT ["python", "-u", "/workspace/handler.py"]
CMD []
