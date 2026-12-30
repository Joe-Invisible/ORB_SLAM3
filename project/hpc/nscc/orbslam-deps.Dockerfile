# Build and run environment for ORB-SLAM3 on NSCC ASPIRE 2A.
#
# The image holds only the dependencies. ORB-SLAM3 itself is compiled later on
# a compute node (build_orbslam.pbs), because its -march=native flag ties the
# binaries to the CPU they are built on.
#
# Ubuntu 22.04 gives the same OpenCV (4.5.4), Eigen (3.4.0) and GCC (11) as the
# development laptop.
FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive

# Package server. Override it when the default is slow, for example:
#   docker build --build-arg UBUNTU_MIRROR=http://azure.archive.ubuntu.com/ubuntu ...
ARG UBUNTU_MIRROR=http://archive.ubuntu.com/ubuntu
RUN sed -i \
        -e "s|http://archive.ubuntu.com/ubuntu|${UBUNTU_MIRROR}|g" \
        -e "s|http://security.ubuntu.com/ubuntu|${UBUNTU_MIRROR}|g" \
        /etc/apt/sources.list

# Toolchain
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        cmake \
        git \
        pkg-config

# Libraries used by ORB-SLAM3 and the project code
RUN apt-get install -y --no-install-recommends \
        libboost-dev \
        libboost-serialization-dev \
        libeigen3-dev \
        libgstreamer1.0-dev \
        libgstreamer-plugins-base1.0-dev \
        libopencv-dev \
        libssl-dev

# Libraries used by Pangolin
RUN apt-get install -y --no-install-recommends \
        libegl1-mesa-dev \
        libepoxy-dev \
        libgl1-mesa-dev \
        libwayland-dev \
        libxkbcommon-dev \
        wayland-protocols

# Pangolin, at the version used on the laptop
RUN git clone --depth 1 --branch v0.9.6 \
        https://github.com/stevenlovegrove/Pangolin.git /tmp/Pangolin \
    && cmake -S /tmp/Pangolin -B /tmp/Pangolin/build \
        -DCMAKE_BUILD_TYPE=Release \
        -DBUILD_EXAMPLES=OFF \
        -DBUILD_TOOLS=OFF \
        -DBUILD_TESTS=OFF \
        -DBUILD_PANGOLIN_PYTHON=OFF \
    && cmake --build /tmp/Pangolin/build -j4 \
    && cmake --install /tmp/Pangolin/build \
    && ldconfig \
    && rm -rf /tmp/Pangolin /var/lib/apt/lists/*
