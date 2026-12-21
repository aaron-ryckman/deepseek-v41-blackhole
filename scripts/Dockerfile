# SPDX-License-Identifier: Apache-2.0
# Ubuntu development image for the pinned tt-metal checkout.
FROM ubuntu:22.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates git git-lfs sudo curl wget python3-pip python3-venv lsb-release gnupg \
    && rm -rf /var/lib/apt/lists/*

# The installer reads the pinned toolchain metadata beside the script.
WORKDIR /opt/deps
COPY install_dependencies.sh ./
COPY tt_metal/sfpi-info.sh tt_metal/sfpi-version ./tt_metal/
RUN ./install_dependencies.sh && rm -rf /var/lib/apt/lists/*

ARG DEV_UID
RUN if ! getent passwd "$DEV_UID" >/dev/null; then \
        useradd --uid "$DEV_UID" --no-create-home --shell /bin/bash ds41; \
    fi
