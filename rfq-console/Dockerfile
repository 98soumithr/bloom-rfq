# Reconstructed 11 Oct 2026 from `docker history rfq-console:demo`.
# The image was built without a build context on this host, so this file is a
# faithful rebuild of the layers the running image actually has. Verify a
# rebuild against the running container before relying on it.
FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY rfq_console ./rfq_console

RUN useradd -r -u 1001 rfq || true
RUN mkdir -p /data && chown -R rfq:rfq /data
USER rfq

EXPOSE 8090
VOLUME ["/data"]
HEALTHCHECK CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:8090' + os.environ.get('ROOT_PATH', '') + '/healthz')"
CMD ["uvicorn", "rfq_console.app:create_app", "--factory", "--host", "0.0.0.0", \
     "--port", "8090", "--workers", "1", "--proxy-headers", \
     "--forwarded-allow-ips", "*"]
