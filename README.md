# CyberSharks Face Scanner

An offline, full-screen face-scanning demo for a USB webcam on the NVIDIA Jetson Orin Nano Super. Python and OpenCV run [YuNet](https://github.com/opencv/opencv_zoo/tree/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/face_detection_yunet) face detection and [SFace](https://github.com/opencv/opencv_zoo/tree/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/face_recognition_sface) recognition locally. The two ONNX model files are included in `models/`. No network, external API, or cloud account is used at runtime.

**This is a demonstration, not an access-control system.** “ACCESS GRANTED” is only an on-screen animation. Recognition can make mistakes, and no physical access decision should depend on it.

## Target and install

Target: Jetson Orin Nano Super, JetPack 7.2.1 / Jetson Linux R39.2.1, Ubuntu 24.04 ARM64, Ubuntu desktop session, and a UVC-compatible USB webcam. NVIDIA's [Orin Nano setup guide](https://docs.nvidia.com/jetson/orin-nano-devkit/user-guide/quick_start.html) identifies this JetPack and BSP combination. Installation needs internet access for Ubuntu packages; operation thereafter is offline.

```bash
./install.sh
./run.sh
```

`install.sh` installs `python3-opencv`, `python3-numpy`, `python3-psutil`, `v4l-utils`, GStreamer capture plugins, and Python's venv from Ubuntu packages. It creates `.venv` with access to those system packages, checks the required OpenCV APIs, and runs a CPU model self-test. This avoids replacing Jetson's OpenCV build with a generic pip wheel. The app prefers stable USB camera paths under `/dev/v4l/by-id`, then tries `/dev/video*`. It tests the camera's default format before trying common YUYV and MJPEG formats, with GStreamer as a fallback when OpenCV supports it. It starts full-screen; press **F** to toggle windowed mode.

For other development machines, create a Python environment, install `requirements.txt`, and run `python scanner.py --self-test` or `python scanner.py --windowed`. Python 3.12 on Ubuntu 24.04 is the deployment target. A connected display is required for the OpenCV window.

## Controls

| Key / command | Action |
| --- | --- |
| **E** | Start enrollment only when exactly one face is visible. |
| Type name, **Enter** | Choose an ASCII name (1–32 characters). |
| **C** | Confirm the participant's consent and capture five live embeddings. |
| **Esc** | Cancel enrollment, or exit from the main view. |
| **Q** | Exit from the main view. |
| **F** | Toggle full-screen. |
| `./run.sh --list` | List enrolled names. |
| `./run.sh --delete "Name"` | Delete a participant's embeddings. |
| `./run.sh --delete-all` | Remove all enrolled embeddings. |
| `./run.sh --camera /dev/video1` | Choose a specific V4L2 device (an index such as `1` also works). |
| `./run.sh --camera-info` | Print device access, supported formats, and capture attempts without opening the UI. |
| `./run.sh --cpu` | Force CPU inference. |
| `./run.sh --no-mirror` | Show the camera without mirror reversal. |

Enrollment requires an operator to obtain consent before pressing **C**. Keep one face in the frame and hold still for roughly two seconds. The app stores five 128-value SFace embeddings, never images or video. Names and embeddings live only in `~/.local/share/cybersharks-face-scanner/enrollments.json` (or `%LOCALAPPDATA%` on Windows), outside the repository. On Linux the directory is mode 700 and the file is mode 600. Embeddings are biometric data: protect the device, limit access, and delete them after the demo. No enrollment is necessary to run the live scanner; unrecognized faces are shown as unknown.

## Performance and compatibility

Inference runs on 640×360 frames to keep the interface responsive. OpenCV DNN CUDA is selected only when the OpenCV build reports a CUDA-capable device; model creation or inference errors fall back to CPU. Most Ubuntu OpenCV packages are CPU builds, so **CPU is the expected reliable path**. `GPU` displays Jetson `tegrastats` GR3D utilization when available; `N/A` is shown otherwise. GPU utilization is separate from whether OpenCV inference is using CUDA. `CPU` is system-wide usage. The display reports live FPS and the selected inference backend.

The SFace similarity threshold is 0.45. This deliberately favors fewer false matches, but real accuracy depends on camera, lighting, pose, and participants. Test with consenting volunteers before a public demo. Low lighting and small or occluded faces may be missed. This application is not anti-spoofing and has no liveness detection.

## Checks and troubleshooting

```bash
./run.sh --self-test
./run.sh --camera-info
./run.sh --windowed --cpu
./run.sh --camera /dev/video1
```

The self-test loads both bundled ONNX models and analyzes a blank frame on CPU. If no camera opens, run `./run.sh --camera-info` and check its output:

- `lsusb` confirms a USB device is connected; a webcam also needs a Linux V4L2 node such as `/dev/video0`. If no node exists, check `dmesg | grep -i uvc` and whether the device supports UVC. Camera software cannot read a device that has no video node.
- For a Logitech C270 shown by `lsusb` but no `/dev/video*`, run `sudo modprobe uvcvideo`, unplug and reconnect the webcam, then run `./run.sh --camera-info`. Installation now attempts to load `uvcvideo` too. If `modprobe` says the module is missing, check `uname -r` against `modinfo -n uvcvideo` and repair the matching Jetson kernel modules; an OpenCV setting cannot replace a missing driver. If the module loads but the node is still absent, inspect `lsusb -t` for `Driver=uvcvideo` and `sudo dmesg | grep -Ei 'uvc|046d|0825|video' | tail -n 30` for probe errors. Running the app as root does not create a missing video node.
- For the exact JetPack 7.2.1 kernel `6.8.12-1021-tegra`, `./repair-camera.sh` checks the installed `nvidia-l4t-kernel` version, reinstalls only that same NVIDIA package if `uvcvideo.ko` is missing, and loads the driver. It stops without reinstalling anything if the kernel or installed package version differs. NVIDIA's [R39.2.1 kernel package](https://repo.download.nvidia.com/jetson/som/pool/main/n/nvidia-l4t-kernel/nvidia-l4t-kernel_6.8.12-tegra-39.2.1-20260806224157_arm64.deb) contains `uvcvideo.ko` under `/lib/modules/6.8.12-1021-tegra/`.
- If the node exists but `readable` or `writable` is false, run `sudo usermod -aG video "$USER"`, then log out and back in before retrying.
- If one `/dev/videoX` node is metadata-only, select the capture node shown by `v4l2-ctl --list-devices` with `--camera /dev/videoX`.
- If supported formats are listed but OpenCV cannot read frames, check whether another application is using the camera and try `./run.sh --camera /dev/videoX --windowed`. The camera-info output lists every attempted mode.

If the OpenCV window does not open, log into the Ubuntu desktop session and run from its terminal. If the camera feed is slow, use `--cpu` for a stable baseline and reduce other system load. Jetson camera, display, thermal, CUDA, and FPS behavior need physical-device validation; the development machine cannot establish those results. NVIDIA's [Jetson validation guide](https://docs.nvidia.com/jetson/archives/r39.2.2/DeveloperGuide/SD/TestPlanValidation.html) uses `v4l2src` for USB webcams.

## Model provenance

Models are pinned to OpenCV Zoo commit `48b10fa505aeb51fbd127fc60a5c660040e823b7` and checked against the Git LFS SHA-256 values when packaged:

| Model | SHA-256 | License |
| --- | --- | --- |
| `face_detection_yunet_2023mar.onnx` | `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4` | [MIT](models/LICENSE-YUNET) |
| `face_recognition_sface_2021dec.onnx` | `0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79` | [Apache-2.0](models/LICENSE-SFACE) |

The application does not upload credentials, photos, or biometric data. `.gitignore` excludes local data and media; never override those exclusions when committing.

## Verification performed before publication

- Windows development machine, Python 3.14 / OpenCV 4.14: both pinned models loaded and YuNet processed a blank frame.
- A temporary public OpenCV sample image produced one detected face; SFace generated a 128-value embedding, local enrollment matched the same face, and deletion removed the entry. The sample image was not committed.
- A 1280×720 interface frame with recognized-face overlay was rendered and visually inspected.
- Camera discovery was exercised on the development machine; no working USB webcam was connected, and the app returned its camera diagnostic cleanly.
- `install.sh` and `run.sh` passed Bash syntax checking. Jetson's `apt` packages, USB webcam, display, `tegrastats`, CUDA fallback, and live FPS require physical testing on the target device.
