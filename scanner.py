#!/usr/bin/env python3
"""Offline CyberSharks face scanner. Recognition is for demonstrations only."""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import psutil


ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
DETECTOR_MODEL = MODEL_DIR / "face_detection_yunet_2023mar.onnx"
RECOGNIZER_MODEL = MODEL_DIR / "face_recognition_sface_2021dec.onnx"
MATCH_THRESHOLD = 0.45  # Conservative demo threshold; tune with consenting volunteers.
VIEW_W, VIEW_H = 1280, 720
FEED_X, FEED_Y, FEED_W, FEED_H = 28, 112, 900, 506
INFER_W, INFER_H = 640, 360
CYAN = (255, 225, 60)  # OpenCV uses BGR.
BLUE = (230, 135, 35)
GREEN = (125, 255, 105)
AMBER = (65, 190, 255)
WHITE = (235, 244, 247)
MUTED = (150, 165, 166)
BG = (17, 14, 7)


def default_data_dir() -> Path:
    if platform.system() == "Windows":
        base = Path(os.environ.get("LOCALAPPDATA", str(Path.home())))
    else:
        base = Path(os.environ.get("XDG_DATA_HOME", str(Path.home() / ".local" / "share")))
    return base / "cybersharks-face-scanner"


def valid_name(name: str) -> bool:
    return bool(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 _-]{0,31}", name))


class EnrollmentStore:
    """Embeddings only; no photos or video are stored."""

    def __init__(self, data_dir: Path):
        self.path = data_dir / "enrollments.json"
        self.people: dict[str, list[np.ndarray]] = {}
        if self.path.exists():
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if data.get("version") != 1 or not isinstance(data.get("people"), dict):
                raise ValueError(f"Unsupported enrollment file: {self.path}")
            for name, samples in data["people"].items():
                if not valid_name(name) or not isinstance(samples, list):
                    raise ValueError(f"Invalid enrollment in {self.path}")
                vectors = [np.asarray(sample, dtype=np.float32).reshape(-1) for sample in samples]
                if any(v.size != 128 or not np.isfinite(v).all() for v in vectors):
                    raise ValueError(f"Invalid embedding in {self.path}")
                self.people[name] = [self._normalize(v) for v in vectors]

    @staticmethod
    def _normalize(vector: np.ndarray) -> np.ndarray:
        norm = float(np.linalg.norm(vector))
        if norm < 1e-8:
            raise ValueError("Empty face embedding")
        return vector.astype(np.float32) / norm

    def save(self) -> None:
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        if os.name != "nt":
            self.path.parent.chmod(0o700)
        payload = {"version": 1, "people": {name: [v.tolist() for v in vectors]
                                           for name, vectors in sorted(self.people.items())}}
        temporary = self.path.with_suffix(".tmp")
        fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump(payload, stream, separators=(",", ":"))
                stream.write("\n")
            os.replace(temporary, self.path)
            if os.name != "nt":
                self.path.chmod(0o600)
        finally:
            temporary.unlink(missing_ok=True)

    def add(self, name: str, samples: list[np.ndarray]) -> None:
        if not valid_name(name):
            raise ValueError("Use 1-32 ASCII letters, digits, spaces, _ or -; start with a letter or digit")
        if name in self.people:
            raise ValueError("Name already enrolled; delete it first to replace the samples")
        if len(samples) < 3:
            raise ValueError("At least three face samples are required")
        self.people[name] = [self._normalize(v.reshape(-1)) for v in samples]
        self.save()

    def delete(self, name: str) -> bool:
        if name not in self.people:
            return False
        del self.people[name]
        self.save()
        return True

    def match(self, feature: np.ndarray) -> tuple[str | None, float]:
        if not self.people:
            return None, 0.0
        feature = self._normalize(feature.reshape(-1))
        ranked = [(name, max(float(np.dot(feature, sample)) for sample in samples))
                  for name, samples in self.people.items() if samples]
        if not ranked:
            return None, 0.0
        name, score = max(ranked, key=lambda pair: pair[1])
        return (name if score >= MATCH_THRESHOLD else None), score


class GpuMonitor:
    """Read Jetson tegrastats if present; show N/A otherwise."""

    def __init__(self):
        self.usage: int | None = None
        self.process: subprocess.Popen | None = None
        executable = shutil.which("tegrastats")
        if executable:
            try:
                self.process = subprocess.Popen([executable, "--interval", "1000"],
                                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                                text=True, bufsize=1)
                threading.Thread(target=self._read, daemon=True).start()
            except OSError:
                self.process = None

    def _read(self) -> None:
        assert self.process is not None and self.process.stdout is not None
        for line in self.process.stdout:
            result = re.search(r"GR3D_FREQ\s+(\d+)%", line)
            if result:
                self.usage = int(result.group(1))

    def close(self) -> None:
        if self.process is not None:
            self.process.terminate()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()


class FaceEngine:
    def __init__(self, prefer_gpu: bool = True):
        for model in (DETECTOR_MODEL, RECOGNIZER_MODEL):
            if not model.is_file() or model.stat().st_size < 100_000:
                raise FileNotFoundError(f"Missing or incomplete model: {model}")
        self.backend = "CPU"
        self.detector = None
        self.recognizer = None
        if prefer_gpu and self._cuda_available():
            try:
                self._create(cv2.dnn.DNN_BACKEND_CUDA, cv2.dnn.DNN_TARGET_CUDA)
                self.backend = "CUDA"
            except (cv2.error, AttributeError):
                self._create(cv2.dnn.DNN_BACKEND_OPENCV, cv2.dnn.DNN_TARGET_CPU)
        else:
            self._create(cv2.dnn.DNN_BACKEND_OPENCV, cv2.dnn.DNN_TARGET_CPU)

    @staticmethod
    def _cuda_available() -> bool:
        try:
            return cv2.cuda.getCudaEnabledDeviceCount() > 0 and hasattr(cv2.dnn, "DNN_BACKEND_CUDA")
        except (AttributeError, cv2.error):
            return False

    def _create(self, backend: int, target: int) -> None:
        self.detector = cv2.FaceDetectorYN.create(str(DETECTOR_MODEL), "", (INFER_W, INFER_H),
                                                  0.78, 0.3, 50, backend, target)
        self.recognizer = cv2.FaceRecognizerSF.create(str(RECOGNIZER_MODEL), "", backend, target)

    def analyze(self, image: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        assert self.detector is not None and self.recognizer is not None
        try:
            self.detector.setInputSize((image.shape[1], image.shape[0]))
            _, faces = self.detector.detect(image)
            if faces is None:
                return []
            results = []
            for face in sorted(faces, key=lambda f: f[2] * f[3], reverse=True)[:5]:
                if face[2] < 35 or face[3] < 35:
                    continue
                aligned = self.recognizer.alignCrop(image, face)
                feature = self.recognizer.feature(aligned)
                results.append((face, feature))
            return results
        except cv2.error:
            if self.backend != "CUDA":
                raise
            self._create(cv2.dnn.DNN_BACKEND_OPENCV, cv2.dnn.DNN_TARGET_CPU)
            self.backend = "CPU"
            return self.analyze(image)


def camera_candidates(requested: str | None) -> list[int | str]:
    if requested is not None:
        return [int(requested) if requested.isdecimal() else requested]
    if platform.system() != "Linux":
        return list(range(6))
    # Stable USB names first; some webcams also expose a metadata-only video node.
    preferred = sorted(Path("/dev/v4l/by-id").glob("*video-index0"))
    nodes = sorted((path for path in Path("/dev").glob("video*")
                    if re.fullmatch(r"video\d+", path.name)),
                   key=lambda path: int(path.name[5:]))
    candidates: list[int | str] = []
    seen: set[Path] = set()
    for path in preferred + nodes:
        resolved = path.resolve()
        if resolved not in seen:
            candidates.append(str(path))
            seen.add(resolved)
    return candidates


def _capture_profiles() -> list[tuple[str, str | None, int | None, int | None]]:
    # Do not force MJPEG before testing the camera's own default mode.
    return [("default", None, None, None),
            ("YUYV 640x480", "YUYV", 640, 480),
            ("MJPG 640x480", "MJPG", 640, 480),
            ("YUYV 1280x720", "YUYV", 1280, 720),
            ("MJPG 1280x720", "MJPG", 1280, 720)]


def _has_frames(capture: cv2.VideoCapture) -> bool:
    for _ in range(10):
        ok, frame = capture.read()
        if ok and frame is not None and frame.size:
            return True
    return False


def _gstreamer_available() -> bool:
    try:
        return cv2.videoio_registry.hasBackend(cv2.CAP_GSTREAMER)
    except (AttributeError, cv2.error):
        return False


def _gstreamer_pipelines(device: str) -> list[tuple[str, str]]:
    sink = "videoconvert ! video/x-raw,format=BGR ! appsink drop=true max-buffers=1 sync=false"
    return [("GStreamer raw", f"v4l2src device={device} ! {sink}"),
            ("GStreamer MJPEG", f"v4l2src device={device} ! image/jpeg ! jpegdec ! {sink}")]


def open_camera(requested: str | None, verbose: bool = False) -> tuple[cv2.VideoCapture, int | str]:
    candidates = camera_candidates(requested)
    if not candidates:
        raise RuntimeError("No /dev/video* device exists. lsusb shows USB enumeration, not a video stream. "
                           "Check that the webcam is UVC-compatible and the uvcvideo driver created a V4L2 node. "
                           "Run ./run.sh --camera-info for diagnostics.")
    attempts: list[str] = []
    for device in candidates:
        if platform.system() == "Linux" and isinstance(device, str):
            if not os.access(device, os.R_OK | os.W_OK):
                attempts.append(f"{device}: no read/write permission")
                continue
        backends = [cv2.CAP_V4L2, cv2.CAP_ANY] if platform.system() == "Linux" else [cv2.CAP_ANY]
        for backend in backends:
            for label, fourcc, width, height in _capture_profiles():
                if verbose:
                    print(f"Trying {device}: {label}, backend {backend}", flush=True)
                capture = None
                try:
                    capture = cv2.VideoCapture(device, backend)
                    if capture.isOpened():
                        if fourcc is not None:
                            capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
                            capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                            capture.set(cv2.CAP_PROP_FPS, 30)
                        if _has_frames(capture):
                            working = capture
                            capture = None
                            return working, device
                except cv2.error:
                    pass
                finally:
                    if capture is not None:
                        capture.release()
                attempts.append(f"{device}: {label} backend {backend} failed")
        if platform.system() == "Linux" and isinstance(device, str) and _gstreamer_available():
            for label, pipeline in _gstreamer_pipelines(device):
                if verbose:
                    print(f"Trying {device}: {label}", flush=True)
                capture = None
                try:
                    capture = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
                    if capture.isOpened() and _has_frames(capture):
                        working = capture
                        capture = None
                        return working, device
                except cv2.error:
                    pass
                finally:
                    if capture is not None:
                        capture.release()
                attempts.append(f"{device}: {label} failed")
    permission = any("permission" in item for item in attempts)
    hint = ("Grant your user video-device access (usually group 'video'), then log out and back in. "
            if permission else "Check supported formats with v4l2-ctl, and whether another app owns the camera. ")
    raise RuntimeError(f"Could not read frames from {', '.join(map(str, candidates))}. {hint}"
                       "Run ./run.sh --camera-info for diagnostics.")


def camera_info(requested: str | None) -> int:
    print("OpenCV:", cv2.__version__, "GStreamer:", _gstreamer_available())
    candidates = camera_candidates(requested)
    print("Video devices:", ", ".join(map(str, candidates)) or "none")
    if platform.system() == "Linux":
        print("Kernel:", platform.release())
        for title, command_line in (("USB driver tree", ["lsusb", "-t"]),
                                    ("UVC module", ["modinfo", "-n", "uvcvideo"])):
            if shutil.which(command_line[0]):
                try:
                    command = subprocess.run(command_line, capture_output=True, text=True,
                                             timeout=10, check=False)
                    print(title + ":\n" + (command.stdout or command.stderr).strip()[:4000])
                except subprocess.TimeoutExpired:
                    print(title + ": timed out")
        import grp
        try:
            in_video_group = grp.getgrnam("video").gr_gid in os.getgroups()
        except KeyError:
            in_video_group = False
        print("video group:", "yes" if in_video_group else "no")
        if shutil.which("v4l2-ctl"):
            command = subprocess.run(["v4l2-ctl", "--list-devices"], capture_output=True,
                                     text=True, timeout=10, check=False)
            print("v4l2-ctl --list-devices:\n", (command.stdout or command.stderr).strip())
            for device in candidates:
                print(f"{device}: readable={os.access(device, os.R_OK)} writable={os.access(device, os.W_OK)}")
                command = subprocess.run(["v4l2-ctl", "-d", str(device), "--list-formats-ext"],
                                         capture_output=True, text=True, timeout=10, check=False)
                print((command.stdout or command.stderr).strip()[:4000])
        else:
            print("v4l2-ctl is missing; rerun ./install.sh to install v4l-utils")
        if not candidates:
            print("Try: sudo modprobe uvcvideo; unplug and reconnect the webcam; then run ./run.sh --camera-info again")
    try:
        capture, device = open_camera(requested, verbose=True)
        print(f"SUCCESS: reading frames from {device}; {capture.get(cv2.CAP_PROP_FRAME_WIDTH):.0f}x"
              f"{capture.get(cv2.CAP_PROP_FRAME_HEIGHT):.0f}")
        capture.release()
        return 0
    except RuntimeError as error:
        print(f"FAILED: {error}")
        return 1


def put(canvas: np.ndarray, label: str, x: int, y: int, scale: float = 0.65,
        color: tuple[int, int, int] = WHITE, weight: int = 1) -> None:
    cv2.putText(canvas, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, weight, cv2.LINE_AA)


def draw_box(canvas: np.ndarray, face: np.ndarray, name: str | None, score: float,
             seconds: float) -> None:
    x = FEED_X + int(face[0] * FEED_W / INFER_W)
    y = FEED_Y + int(face[1] * FEED_H / INFER_H)
    w = int(face[2] * FEED_W / INFER_W)
    h = int(face[3] * FEED_H / INFER_H)
    x, y = max(FEED_X, x), max(FEED_Y, y)
    w = min(w, FEED_X + FEED_W - x)
    h = min(h, FEED_Y + FEED_H - y)
    if w < 8 or h < 8:
        return
    color = GREEN if name else CYAN
    size = max(14, min(w, h) // 5)
    for sx in (x, x + w):
        dx = size if sx == x else -size
        for sy in (y, y + h):
            dy = size if sy == y else -size
            cv2.line(canvas, (sx, sy), (sx + dx, sy), color, 3, cv2.LINE_AA)
            cv2.line(canvas, (sx, sy), (sx, sy + dy), color, 3, cv2.LINE_AA)
    scan_y = y + int((seconds * 0.65 % 1.0) * h)
    cv2.line(canvas, (x + 3, scan_y), (x + w - 3, scan_y), color, 1, cv2.LINE_AA)
    label = name.upper() if name else "UNKNOWN FACE"
    put(canvas, label, x + 4, max(FEED_Y + 23, y - 10), 0.57, color, 2)
    if name:
        put(canvas, f"SIMILARITY {score:.2f}", x + 4, min(FEED_Y + FEED_H - 8, y + h + 21),
            0.47, color)


def render(frame: np.ndarray, results: list[tuple[np.ndarray, str | None, float]],
           fps: float, cpu: float, gpu: int | None, backend: str, camera_index: int | str,
           enrolled_count: int, phase: str, typed_name: str, notice: str,
           notice_until: float) -> np.ndarray:
    now = time.monotonic()
    canvas = np.full((VIEW_H, VIEW_W, 3), BG, dtype=np.uint8)
    camera = cv2.resize(frame, (FEED_W, FEED_H))
    camera = cv2.convertScaleAbs(camera, alpha=0.85, beta=-7)
    canvas[FEED_Y:FEED_Y + FEED_H, FEED_X:FEED_X + FEED_W] = camera
    cv2.rectangle(canvas, (FEED_X, FEED_Y), (FEED_X + FEED_W, FEED_Y + FEED_H), BLUE, 1)
    cv2.rectangle(canvas, (0, 0), (VIEW_W - 1, VIEW_H - 1), BLUE, 2)
    put(canvas, "CYBERSHARKS", 28, 52, 1.0, CYAN, 2)
    put(canvas, "// FACE SCANNER", 270, 52, 0.62, WHITE, 1)
    put(canvas, "LOCAL VISION SYSTEM  /  OFFLINE", 29, 82, 0.42, MUTED)
    put(canvas, time.strftime("%H:%M:%S"), 1120, 49, 0.65, CYAN)
    put(canvas, "LIVE CAMERA", FEED_X + 12, FEED_Y + 26, 0.48, CYAN, 1)

    for face, name, score in results:
        draw_box(canvas, face, name, score, now)

    panel_x = 958
    cv2.rectangle(canvas, (panel_x, FEED_Y), (1252, FEED_Y + FEED_H), BLUE, 1)
    put(canvas, "SCAN STATUS", panel_x + 18, 152, 0.59, CYAN, 2)
    target = results[0] if results else None
    if target and target[1]:
        state, color, sub = "ACCESS GRANTED", GREEN, target[1].upper()
    elif target:
        state, color, sub = "UNKNOWN FACE", AMBER, "NOT ENROLLED"
    else:
        state, color, sub = "SCANNING...", CYAN, "POSITION FACE IN FRAME"
    pulse = 0.75 + 0.25 * (1 + np.sin(now * 4)) / 2
    state_color = tuple(int(v * pulse) for v in color)
    put(canvas, state, panel_x + 18, 218, 0.55, state_color, 2)
    put(canvas, sub[:21], panel_x + 18, 245, 0.42, WHITE)
    cv2.line(canvas, (panel_x + 18, 266), (1233, 266), BLUE, 1)
    metrics = [("FACES", str(len(results))), ("ENROLLED", str(enrolled_count)),
               ("FPS", f"{fps:.1f}"), ("CPU", f"{cpu:.0f}%"),
               ("GPU", f"{gpu}%" if gpu is not None else "N/A"),
               ("INFERENCE", backend), ("CAMERA", Path(str(camera_index)).name[:16])]
    for row, (label, value) in enumerate(metrics):
        y = 307 + row * 39
        put(canvas, label, panel_x + 18, y, 0.45, MUTED)
        put(canvas, value, panel_x + 168, y, 0.55, CYAN, 1)
    put(canvas, "DEMO ONLY - NO DOOR CONTROL", panel_x + 17, 599, 0.33, MUTED)

    if phase == "name":
        prompt = f"ENROLL NAME: {typed_name}_    [ENTER] NEXT  [ESC] CANCEL"
    elif phase == "consent":
        prompt = f"{typed_name.upper()}: CONFIRM CONSENT WITH [C]   [ESC] CANCEL"
    elif phase == "capture":
        prompt = "ENROLLING: HOLD STILL, ONE FACE IN FRAME..."
    elif notice and now < notice_until:
        prompt = notice
    else:
        prompt = "[E] ENROLL WITH CONSENT     [Q] QUIT     [F] FULL SCREEN"
    cv2.rectangle(canvas, (27, 637), (1253, 686), (30, 36, 31), -1)
    put(canvas, prompt[:84], 40, 669, 0.58, CYAN if phase != "consent" else AMBER, 1)
    return canvas


def run(args: argparse.Namespace, store: EnrollmentStore) -> None:
    engine = FaceEngine(prefer_gpu=not args.cpu)
    camera, camera_index = open_camera(args.camera)
    monitor = GpuMonitor()
    print(f"Camera {camera_index}; inference: {engine.backend}; enrollments: {store.path}")
    window = "CyberSharks Face Scanner"
    phase = "idle"
    typed_name = ""
    samples: list[np.ndarray] = []
    last_sample = 0.0
    notice = ""
    notice_until = 0.0
    full_screen = not args.windowed
    fps = 0.0
    last_frame = time.monotonic()
    last_stats = 0.0
    cpu = 0.0
    missing = 0
    try:
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window, VIEW_W, VIEW_H)
        if full_screen:
            cv2.setWindowProperty(window, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        while True:
            ok, frame = camera.read()
            if not ok or frame is None or not frame.size:
                missing += 1
                if missing >= 30:
                    raise RuntimeError("Camera stopped delivering frames")
                time.sleep(0.03)
                continue
            missing = 0
            if args.mirror:
                frame = cv2.flip(frame, 1)
            image = cv2.resize(frame, (INFER_W, INFER_H), interpolation=cv2.INTER_AREA)
            analyzed = engine.analyze(image)
            results = []
            for face, feature in analyzed:
                name, score = store.match(feature)
                results.append((face, name, score))
            now = time.monotonic()
            delta = max(1e-4, now - last_frame)
            fps = (0.85 * fps + 0.15 / delta) if fps else 1 / delta
            last_frame = now
            if now - last_stats >= 1:
                cpu = psutil.cpu_percent(interval=None)
                last_stats = now
            if phase == "capture" and len(analyzed) == 1:
                face, feature = analyzed[0]
                if face[2] >= 65 and face[3] >= 65 and now - last_sample >= 0.25:
                    samples.append(feature.copy())
                    last_sample = now
                    if len(samples) >= 5:
                        try:
                            store.add(typed_name, samples)
                            notice = f"ENROLLED {typed_name.upper()} LOCALLY (EMBEDDINGS ONLY)"
                        except (OSError, ValueError) as error:
                            notice = f"ENROLLMENT FAILED: {error}"
                        notice_until = now + 5
                        phase, typed_name, samples = "idle", "", []
            canvas = render(image, results, fps, cpu, monitor.usage, engine.backend,
                            camera_index, len(store.people), phase, typed_name, notice, notice_until)
            cv2.imshow(window, canvas)
            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                if phase != "idle":
                    phase, typed_name, samples = "idle", "", []
                else:
                    break
            elif phase == "name":
                if key in (10, 13):
                    if valid_name(typed_name) and typed_name not in store.people:
                        phase = "consent"
                    else:
                        notice = "INVALID OR EXISTING NAME"
                        notice_until = now + 3
                elif key in (8, 127):
                    typed_name = typed_name[:-1]
                elif 32 <= key <= 126 and len(typed_name) < 32:
                    candidate = typed_name + chr(key)
                    if not typed_name or valid_name(candidate):
                        typed_name = candidate
            elif phase == "consent":
                if key in (ord("c"), ord("C")):
                    phase, samples, last_sample = "capture", [], 0.0
            elif phase == "idle":
                if key in (ord("q"), ord("Q")):
                    break
                if key in (ord("e"), ord("E")):
                    if len(analyzed) == 1:
                        phase, typed_name = "name", ""
                    else:
                        notice, notice_until = "SHOW EXACTLY ONE FACE TO ENROLL", now + 3
                if key in (ord("f"), ord("F")):
                    full_screen = not full_screen
                    cv2.setWindowProperty(window, cv2.WND_PROP_FULLSCREEN,
                                          cv2.WINDOW_FULLSCREEN if full_screen else cv2.WINDOW_NORMAL)
    finally:
        camera.release()
        monitor.close()
        cv2.destroyAllWindows()


def self_test() -> None:
    engine = FaceEngine(prefer_gpu=False)
    blank = np.zeros((INFER_H, INFER_W, 3), dtype=np.uint8)
    assert engine.analyze(blank) == []
    print(f"PASS: OpenCV {cv2.__version__}; YuNet and SFace load; blank frame analyzed on CPU")
    print(f"Camera and Jetson GPU tests require the target hardware.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Offline CyberSharks face scanner")
    parser.add_argument("--camera", help="Use a camera index or /dev/videoX path")
    parser.add_argument("--camera-info", action="store_true", help="Print device formats and probe capture modes")
    parser.add_argument("--windowed", action="store_true", help="Start in a resizable window")
    parser.add_argument("--cpu", action="store_true", help="Force CPU inference")
    parser.add_argument("--no-mirror", dest="mirror", action="store_false", help="Do not mirror webcam view")
    parser.add_argument("--data-dir", type=Path, default=default_data_dir(), help="Private enrollment directory")
    parser.add_argument("--list", action="store_true", help="List locally enrolled names")
    parser.add_argument("--delete", metavar="NAME", help="Delete one local enrollment")
    parser.add_argument("--delete-all", action="store_true", help="Delete every local enrollment")
    parser.add_argument("--self-test", action="store_true", help="Check model loading and blank-frame inference")
    args = parser.parse_args()
    try:
        if args.self_test:
            self_test()
            return 0
        if args.camera_info:
            return camera_info(args.camera)
        store = EnrollmentStore(args.data_dir)
        if args.list:
            print("\n".join(sorted(store.people)) if store.people else "No enrolled participants")
        elif args.delete:
            if not store.delete(args.delete):
                print(f"Not enrolled: {args.delete}", file=sys.stderr)
                return 1
            print(f"Deleted {args.delete}")
        elif args.delete_all:
            store.people.clear()
            store.save()
            print("All local enrollments deleted")
        else:
            run(args, store)
        return 0
    except (cv2.error, OSError, RuntimeError, ValueError) as error:
        print(f"CyberSharks error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
