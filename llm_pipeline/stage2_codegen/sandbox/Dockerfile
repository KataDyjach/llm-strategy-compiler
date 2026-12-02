# Stage two sandbox (decision E (a), 21 Oct 2026): generated modules run here with no network, inputs mounted read-only.
# The library versions follow environment.yml (pandas 2.3.1, pyarrow 18.1.0, numpy 2.2.6, scipy 1.16.0); LIBS (a).
FROM python:3.12-slim
RUN pip install --no-cache-dir pandas==2.3.1 pyarrow==18.1.0 numpy==2.2.6 scipy==1.16.0
# 22 Oct 2026 (IPCA (a), L3 and L5): the oracle's IPCA package with the versions of environment.yml; build as stage2-sandbox:2
RUN pip install --no-cache-dir numba==0.61.2 scikit-learn==1.7.1 progressbar==2.5 ipca==0.6.7
RUN useradd -m runner
USER runner
WORKDIR /work
