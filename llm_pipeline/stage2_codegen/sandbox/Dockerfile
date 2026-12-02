# Sandbox of the code generation stage: generated programs run here with no network and read-only inputs.
# Build:  docker build -t stage2-sandbox:2 llm_pipeline/stage2_codegen/sandbox
# The library versions follow environment.yml (pandas 2.3.1, pyarrow 18.1.0, numpy 2.2.6, scipy 1.16.0).
FROM python:3.12-slim
RUN pip install --no-cache-dir pandas==2.3.1 pyarrow==18.1.0 numpy==2.2.6 scipy==1.16.0
# The reference pipeline's IPCA package and its dependencies, with the versions of environment.yml (needed by levels L3 and L5).
RUN pip install --no-cache-dir numba==0.61.2 scikit-learn==1.7.1 progressbar==2.5 ipca==0.6.7
RUN useradd -m runner
USER runner
WORKDIR /work
