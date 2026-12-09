FROM mcr.microsoft.com/devcontainers/base:ubuntu-24.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential clang cmake pkg-config curl wget unzip python3 python3-venv \
    libx11-dev libxcursor-dev libxrandr-dev libxi-dev libgl1-mesa-dev \
    libxkbcommon0 libxkbcommon-x11-0 \
    libasound2-dev libgtk-3-dev libdbus-1-dev libwayland-dev libvulkan-dev \
    xvfb xfce4 xfce4-goodies x11vnc novnc websockify \
    xdg-utils xdg-desktop-portal xdg-desktop-portal-gtk \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

EXPOSE 6080
