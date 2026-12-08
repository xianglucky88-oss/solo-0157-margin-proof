ARG BASE_IMAGE=python:3.11.2-slim-bullseye
FROM ${BASE_IMAGE}
WORKDIR /opt/margin-proof
COPY marginproof/ marginproof/
COPY example.py example.py
RUN python3 -c 'import sys; assert sys.version_info[:3] == (3, 11, 2)' && python3 -m compileall -q marginproof example.py
CMD ["python3", "-B", "example.py"]
