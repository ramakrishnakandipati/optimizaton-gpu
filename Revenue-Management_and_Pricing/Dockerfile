# NOTE: not built or tested. Run with: docker run --gpus all -p 127.0.0.1:5000:5000 -p 127.0.0.1:8501:8501 <image>
# The API has no authentication: publish the ports on 127.0.0.1 only, as above.
FROM nvidia/cuda:12.9.1-runtime-ubuntu24.04

RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-venv libatomic1 \
    && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH XLA_PYTHON_CLIENT_PREALLOCATE=false RMS_HOST=0.0.0.0

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY config config
COPY api api
COPY src src
COPY ui ui
COPY scripts scripts

RUN useradd --create-home rms && mkdir -p outputs && chown -R rms:rms /app
USER rms
EXPOSE 5000 8501
CMD ["bash", "-c", "python api/app.py & exec streamlit run ui/streamlit_app.py --server.address 0.0.0.0 --server.headless true"]
