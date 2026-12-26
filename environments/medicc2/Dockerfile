FROM anaconda/miniconda

LABEL author="amcpherson"

# docker build --platform linux/x86_64 -t amcpherson/medicc2:latest .
# docker push amcpherson/medicc2:latest

RUN apt-get update -y
RUN apt-get install vim git g++ -y

RUN conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main
RUN conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r

# medicc2 is built from source below, so conda only provides python and openfst.
# Note we cannot also `conda install medicc2`: bioconda's medicc2 pins openfst
# >=1.8.2,<1.8.3, but the current source tree's fstlib targets the openfst 1.8.4
# API, and the two pins are unsatisfiable together.
RUN conda install -y -c conda-forge python=3.10 openfst=1.8.4

# The remaining python dependencies come from pip via setup.py's install_requires.
# Pinned to master as of 2026-02-27; this commit also pins the fstlib submodule.
ARG MEDICC2_COMMIT=3f1b8a69c1ad9ea1b4ec024faf69f5f3adcecaea
RUN git clone https://bitbucket.org/schwarzlab/medicc2.git /opt/medicc2 \
 && git -C /opt/medicc2 checkout ${MEDICC2_COMMIT} \
 && git -C /opt/medicc2 submodule update --init --recursive \
 && pip install "/opt/medicc2[Parallelization]"

RUN echo "import sys; sys.setrecursionlimit(int(1e6))" >> "$(python -c 'import os, medicc; print(os.path.dirname(medicc.__file__))')/core.py"

USER root
