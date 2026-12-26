# CPU toolchain: GCC + OpenMP + Open MPI + Python (for the plots)
FROM ubuntu:24.04
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential openmpi-bin libopenmpi-dev time git \
      python3 python3-numpy python3-matplotlib \
 && rm -rf /var/lib/apt/lists/*
# containers run as root; Open MPI refuses that unless told otherwise
ENV OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
WORKDIR /work
