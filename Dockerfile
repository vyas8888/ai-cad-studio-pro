FROM debian:bookworm-slim

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    CAD_FOLDER=/app/cad_data \
    OUTPUT_FOLDER=/app/cad_data/Dynamic_Output \
    FREECAD_CMD=freecadcmd \
    PUBLIC_MODE=on \
    ALLOW_DELETE=false \
    RATE_LIMIT_PER_MIN=15 \
    GEMINI_MODEL=gemini-3.5-flash-lite \
    PORT=8000

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    freecad \
    freecad-python3 \
    libgl1 \
    libglu1-mesa \
    libxrender1 \
    libxi6 \
    libxext6 \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && if [ ! -x /usr/bin/freecadcmd ] && [ -x /usr/lib/freecad/bin/freecadcmd-python3 ]; then ln -sf /usr/lib/freecad/bin/freecadcmd-python3 /usr/local/bin/freecadcmd; fi

WORKDIR /app

COPY requirements.txt .
RUN pip3 install --no-cache-dir --break-system-packages -r requirements.txt

COPY . .

RUN mkdir -p /app/cad_data/Dynamic_Output && chmod -R 777 /app/cad_data && chmod -R a+rX /app

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
  CMD python3 -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", 8000)}/health')"

CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-8000}"]
