#!/usr/bin/env bash
# Restore the official UVC module for JetPack 7.2.1 without upgrading the kernel.
set -euo pipefail

EXPECTED_KERNEL=6.8.12-1021-tegra
EXPECTED_PACKAGE=6.8.12-tegra-39.2.1-20260806224157
MODULE="/lib/modules/${EXPECTED_KERNEL}/kernel/drivers/media/usb/uvc/uvcvideo.ko"

if [[ "$(uname -r)" != "$EXPECTED_KERNEL" ]]; then
  echo "Stopped: this repair targets $EXPECTED_KERNEL; running kernel is $(uname -r)." >&2
  exit 1
fi

installed=$(dpkg-query -W -f='${Version}' nvidia-l4t-kernel 2>/dev/null || true)
if [[ "$installed" != "$EXPECTED_PACKAGE" ]]; then
  echo "Stopped: nvidia-l4t-kernel is '${installed:-not installed}', expected $EXPECTED_PACKAGE." >&2
  echo "The installed package and running kernel must be checked before changing kernel files." >&2
  exit 1
fi

if [[ ! -f "$MODULE" ]]; then
  echo "Restoring the missing UVC module from the matching NVIDIA kernel package..."
  sudo apt-get update
  if ! apt-cache madison nvidia-l4t-kernel | grep -Fq "$EXPECTED_PACKAGE"; then
    echo "Stopped: the matching package version is unavailable from configured APT repositories." >&2
    exit 1
  fi
  sudo apt-get install --reinstall -y "nvidia-l4t-kernel=$EXPECTED_PACKAGE"
fi

if [[ ! -f "$MODULE" ]]; then
  echo "The matching package did not restore $MODULE. No further changes were made." >&2
  exit 1
fi

sudo depmod -a "$EXPECTED_KERNEL"
sudo modprobe uvcvideo
if command -v udevadm >/dev/null 2>&1; then
  sudo udevadm settle --timeout=10 || true
fi

if compgen -G '/dev/video*' >/dev/null; then
  echo "Video device found:"
  ls -l /dev/video*
  echo "Now run ./run.sh --camera-info and ./run.sh --windowed as your normal user."
else
  echo "UVC driver loaded, but no video device appeared. Unplug and reconnect the webcam, then run ./run.sh --camera-info."
fi
