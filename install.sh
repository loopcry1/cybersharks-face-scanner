#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

if [[ "$(uname -s)" != Linux ]]; then
  echo "install.sh is for Ubuntu Linux on Jetson. On other systems, use Python and requirements.txt." >&2
  exit 1
fi

if [[ "$(uname -m)" == aarch64 ]]; then
  if [[ -f /etc/os-release ]]; then
    # shellcheck disable=SC1091
    source /etc/os-release
    if [[ "${ID:-}" != ubuntu || "${VERSION_ID:-}" != 24.04 ]]; then
      echo "Warning: tested target is Ubuntu 24.04 ARM64; found ${PRETTY_NAME:-unknown}." >&2
    fi
  fi
  if [[ -r /etc/nv_tegra_release ]] && ! grep -Eq 'R39.*REVISION: 2\.1' /etc/nv_tegra_release; then
    echo "Warning: JetPack 7.2.1 normally reports L4T R39 revision 2.1." >&2
  fi
fi

echo "Installing OpenCV and Python dependencies from Ubuntu packages..."
sudo apt-get update
sudo apt-get install -y python3 python3-venv python3-opencv python3-numpy python3-psutil \
  libgl1 v4l-utils gstreamer1.0-tools gstreamer1.0-plugins-base gstreamer1.0-plugins-good

if [[ "$(uname -m)" == aarch64 ]] && command -v modprobe >/dev/null 2>&1; then
  echo "Loading the USB Video Class driver for USB webcams..."
  if ! sudo modprobe uvcvideo; then
    echo "Warning: uvcvideo could not load. Check that the running Jetson kernel has its matching modules installed." >&2
  fi
  if command -v udevadm >/dev/null 2>&1; then
    sudo udevadm settle --timeout=10 || true
  fi
  if ! compgen -G '/dev/video*' >/dev/null; then
    echo "Warning: no /dev/video* device exists. Unplug and reconnect the webcam, then run ./run.sh --camera-info." >&2
  fi
fi

python3 -m venv --system-site-packages .venv
.venv/bin/python - <<'PY'
import cv2
import numpy
import psutil
from pathlib import Path

parts = tuple(int(part) for part in cv2.__version__.split('.')[:2])
if parts < (4, 6):
    raise SystemExit(f"OpenCV {cv2.__version__} is too old; version 4.6 or newer is required")
if not hasattr(cv2, 'FaceDetectorYN') or not hasattr(cv2, 'FaceRecognizerSF'):
    raise SystemExit('System OpenCV lacks FaceDetectorYN or FaceRecognizerSF; install a full OpenCV DNN build')
for model in Path('models').glob('*.onnx'):
    if model.stat().st_size < 100_000:
        raise SystemExit(f'Incomplete model: {model}')
print(f'OpenCV {cv2.__version__}, NumPy {numpy.__version__}, psutil {psutil.__version__}')
PY

.venv/bin/python scanner.py --self-test
echo "Installation complete. Start with ./run.sh (camera and display required)."
