FROM ubuntu:24.04
# Python 3.12, and the graphics libraries that the face tracker (MediaPipe) and OpenCV load
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates python3 python3-venv libegl1 libgles2 libgl1 libglib2.0-0t64 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
RUN python3 -m venv /venv
ENV PATH=/venv/bin:$PATH M4_DATA=/data PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp
COPY requirements.lock .
RUN pip install --no-cache-dir -r requirements.lock
COPY m4avatar m4avatar
RUN useradd -r -m app && mkdir /data && chown app /data
USER app
VOLUME /data
HEALTHCHECK --start-period=30s CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8090/healthz', timeout=5)"
CMD ["python", "-m", "m4avatar.server"]
