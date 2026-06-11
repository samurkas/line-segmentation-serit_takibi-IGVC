import argparse
import glob
import os
import time
from pathlib import Path

import cv2
import numpy as np


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_ENGINE_PATH = PROJECT_DIR / "segment.engine"
DEFAULT_USB_NAME = "Logitech"
DEFAULT_CAMERA_WIDTH = 1280
DEFAULT_CAMERA_HEIGHT = 720
DEFAULT_CAMERA_FPS = 30
DEFAULT_CAMERA_FOURCC = "MJPG"
LOCAL_ULTRALYTICS_DIR = PROJECT_DIR / ".ultralytics"
LOCAL_ULTRALYTICS_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(LOCAL_ULTRALYTICS_DIR))


def parse_camera_source(source: str):
    if source.lower() in ("auto", "usb"):
        return source.lower()
    if source.isdigit():
        return int(source)
    return source


def choose_device(requested_device: str) -> str:
    if requested_device != "auto":
        print(f"Using requested device: {requested_device}")
        return requested_device

    import torch

    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        print(f"CUDA detected: {name}")
        return "cuda:0"

    print("CUDA is not available; TensorRT .engine inference needs NVIDIA GPU/CUDA.")
    print("If this PC has an RTX 4060, fix/check the NVIDIA driver first: nvidia-smi")
    return "cpu"


def apply_preprocess(frame, mode: str, gamma: float):
    if mode == "none" and abs(gamma - 1.0) < 0.001:
        return frame

    output = frame

    if mode in ("clahe", "both"):
        lab = cv2.cvtColor(output, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_channel = clahe.apply(l_channel)
        lab = cv2.merge((l_channel, a_channel, b_channel))
        output = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    if mode in ("gamma", "both") or abs(gamma - 1.0) >= 0.001:
        inv_gamma = 1.0 / max(gamma, 0.01)
        table = np.array(
            [((value / 255.0) ** inv_gamma) * 255 for value in range(256)],
            dtype=np.uint8,
        )
        output = cv2.LUT(output, table)

    return output


def clean_binary_mask(mask):
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    return mask


def yolo_masks_to_binary(result, frame_shape, min_area: float):
    height, width = frame_shape[:2]
    mask = np.zeros((height, width), dtype=np.uint8)

    if result.masks is None:
        return yolo_boxes_to_binary(result, frame_shape, min_area)

    polygons = getattr(result.masks, "xy", None)
    if polygons:
        for polygon in polygons:
            points = np.asarray(polygon, dtype=np.int32)
            if len(points) >= 3:
                cv2.fillPoly(mask, [points], 255)
    else:
        data = result.masks.data
        if hasattr(data, "detach"):
            data = data.detach().cpu().numpy()
        for item in data:
            resized = cv2.resize(item.astype(np.float32), (width, height))
            mask[resized > 0.5] = 255

    if min_area > 1:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filtered = np.zeros_like(mask)
        for contour in contours:
            if cv2.contourArea(contour) >= min_area:
                cv2.drawContours(filtered, [contour], -1, 255, -1)
        mask = filtered

    return clean_binary_mask(mask)


def yolo_boxes_to_binary(result, frame_shape, min_area: float):
    height, width = frame_shape[:2]
    mask = np.zeros((height, width), dtype=np.uint8)
    boxes = getattr(result, "boxes", None)

    if boxes is None or getattr(boxes, "xyxy", None) is None:
        return mask

    xyxy = boxes.xyxy
    if hasattr(xyxy, "detach"):
        xyxy = xyxy.detach().cpu().numpy()
    else:
        xyxy = np.asarray(xyxy)

    for box in xyxy:
        x1, y1, x2, y2 = box[:4]
        x1 = int(np.clip(round(float(x1)), 0, width - 1))
        y1 = int(np.clip(round(float(y1)), 0, height - 1))
        x2 = int(np.clip(round(float(x2)), 0, width - 1))
        y2 = int(np.clip(round(float(y2)), 0, height - 1))

        if x2 <= x1 or y2 <= y1:
            continue

        box_area = float((x2 - x1) * (y2 - y1))
        if box_area < min_area:
            continue

        cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)

    return clean_binary_mask(mask)


def video_device_info(device_path: str) -> dict:
    device_name = Path(device_path).name
    sysfs_dir = Path("/sys/class/video4linux") / device_name
    name_path = sysfs_dir / "name"

    try:
        name = name_path.read_text(encoding="utf-8").strip()
    except OSError:
        name = "unknown"

    try:
        real_device_path = str((sysfs_dir / "device").resolve())
    except OSError:
        real_device_path = ""

    return {
        "path": device_path,
        "name": name,
        "is_usb": "/usb" in real_device_path.lower(),
    }


def list_video_devices() -> list[dict]:
    return [video_device_info(path) for path in sorted(glob.glob("/dev/video*"))]


def print_video_devices() -> None:
    devices = list_video_devices()
    if not devices:
        print("No /dev/video* devices found.")
        return

    print("Video devices:")
    for info in devices:
        kind = "USB" if info["is_usb"] else "internal/other"
        print(f"  {info['path']} | {kind} | {info['name']}")


def camera_name_matches(info: dict, name_filter: str) -> bool:
    if not name_filter:
        return True

    haystack = " ".join(str(info.get(key, "")) for key in ("path", "name")).lower()
    needles = [
        item.strip().lower()
        for item in name_filter.replace(",", " ").split()
        if item.strip()
    ]
    return any(needle in haystack for needle in needles)


def camera_fourcc_to_string(value: float) -> str:
    code = int(value)
    chars = []
    for shift in (0, 8, 16, 24):
        char_code = (code >> shift) & 0xFF
        if 32 <= char_code <= 126:
            chars.append(chr(char_code))
    return "".join(chars) if chars else "unknown"


def configure_capture_format(cap, width: int, height: int, fps: int, fourcc: str) -> None:
    if fourcc:
        normalized = fourcc.strip().upper()
        if len(normalized) == 4:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*normalized))
        else:
            print(f"Ignoring invalid FOURCC {fourcc!r}; expected 4 characters such as MJPG.")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if fps > 0:
        cap.set(cv2.CAP_PROP_FPS, fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)


def print_capture_format(cap) -> None:
    width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    fps = cap.get(cv2.CAP_PROP_FPS)
    fourcc = camera_fourcc_to_string(cap.get(cv2.CAP_PROP_FOURCC))
    print(f"Camera format: {width:.0f}x{height:.0f} @ {fps:.1f} FPS, FOURCC={fourcc}")


def camera_candidates(source, max_index: int, usb_name: str = "") -> list:
    if source not in ("auto", "usb"):
        return [source]

    candidates = []
    devices = list_video_devices()
    if source == "usb":
        usb_devices = [info for info in devices if info["is_usb"]]
        devices = usb_devices if usb_devices else devices
        if usb_name and devices:
            matched_devices = [info for info in devices if camera_name_matches(info, usb_name)]
            if matched_devices:
                devices = matched_devices
            else:
                print(f"No camera matched --usb-name {usb_name!r}; trying visible video devices.")

    for info in devices:
        path = info["path"]
        kind = "USB" if info["is_usb"] else "internal/other"
        print(f"Found {kind} camera node: {path} ({info['name']})")
        candidates.append(path)

    if source == "auto" or not candidates:
        candidates.extend(range(max_index + 1))

    unique = []
    seen = set()
    for item in candidates:
        key = str(item)
        if key not in seen:
            unique.append(item)
            seen.add(key)
    return unique


def open_capture(
    source,
    width: int,
    height: int,
    max_index: int,
    usb_name: str = "",
    fps: int = DEFAULT_CAMERA_FPS,
    fourcc: str = DEFAULT_CAMERA_FOURCC,
):
    for candidate in camera_candidates(source, max_index, usb_name):
        print(f"Trying camera/source: {candidate}")
        if isinstance(candidate, int) or str(candidate).startswith("/dev/video"):
            cap = cv2.VideoCapture(candidate, cv2.CAP_V4L2)
            configure_capture_format(cap, width, height, fps, fourcc)
        else:
            cap = cv2.VideoCapture(candidate)

        if not cap.isOpened():
            cap.release()
            continue

        ok, frame = cap.read()
        if ok:
            print(f"Opened camera/source: {candidate}")
            print_capture_format(cap)
            return cap, str(candidate), frame

        cap.release()

    return None, None, None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Test a TensorRT YOLO segmentation engine with a USB camera."
    )
    parser.add_argument(
        "--model",
        default=str(DEFAULT_ENGINE_PATH),
        help="Path to TensorRT .engine model. Default: segment.engine",
    )
    parser.add_argument(
        "--source",
        default="usb",
        help="Camera source: usb, auto, camera index, /dev/videoX, or video path. Default: usb",
    )
    parser.add_argument(
        "--usb-name",
        default=DEFAULT_USB_NAME,
        help=f"Optional USB camera name/path filter. Default: {DEFAULT_USB_NAME}",
    )
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--width", type=int, default=DEFAULT_CAMERA_WIDTH)
    parser.add_argument("--height", type=int, default=DEFAULT_CAMERA_HEIGHT)
    parser.add_argument("--fps", type=int, default=DEFAULT_CAMERA_FPS)
    parser.add_argument("--fourcc", default=DEFAULT_CAMERA_FOURCC)
    parser.add_argument("--camera-scan", type=int, default=10)
    parser.add_argument(
        "--preprocess",
        choices=("none", "clahe", "gamma", "both"),
        default="none",
    )
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--min-area", type=float, default=250.0)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--save-dir", default=str(PROJECT_DIR / "captures"))
    parser.add_argument("--list-cameras", action="store_true")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Skip Ultralytics plotting and mask conversion; useful for measuring raw TensorRT speed.",
    )
    return parser


def draw_status(frame, fps: float, timings: dict, source_name: str, args) -> None:
    lines = [
        f"TensorRT: {Path(args.model).name}",
        f"source={source_name} imgsz={args.imgsz} conf={args.conf:.2f}",
        f"fps={fps:.1f} infer={timings['infer']:.1f}ms",
        f"cap={timings['capture']:.1f} plot={timings['plot']:.1f} mask={timings['mask']:.1f}ms",
        "q: quit  m: mask  s: save",
    ]

    x, y = 18, 30
    for line in lines:
        cv2.putText(
            frame,
            line,
            (x + 1, y + 1),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.68,
            (0, 0, 0),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            line,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.68,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        y += 28


def save_frame(save_dir: Path, raw_frame, annotated_frame) -> None:
    save_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    raw_path = save_dir / f"{stamp}_raw.jpg"
    annotated_path = save_dir / f"{stamp}_tensorrt.jpg"
    cv2.imwrite(str(raw_path), raw_frame)
    cv2.imwrite(str(annotated_path), annotated_frame)
    print(f"\nSaved: {raw_path}")
    print(f"Saved: {annotated_path}")


def run_warmup(model, frame, args, device: str) -> None:
    if args.warmup <= 0:
        return

    print(f"Running {args.warmup} TensorRT warmup inference(s)...")
    inference_frame = apply_preprocess(frame, args.preprocess, args.gamma)
    for _ in range(args.warmup):
        model.predict(
            source=inference_frame,
            conf=args.conf,
            imgsz=args.imgsz,
            device=device,
            verbose=False,
        )


def main() -> int:
    args = build_parser().parse_args()
    model_path = Path(args.model).expanduser().resolve()
    save_dir = Path(args.save_dir).expanduser().resolve()
    source = parse_camera_source(str(args.source))

    if args.list_cameras:
        print_video_devices()
        return 0

    if not model_path.exists():
        print(f"TensorRT model not found: {model_path}")
        print("Expected default path: segment.engine")
        return 1

    if model_path.suffix.lower() != ".engine":
        print(f"Warning: {model_path.name} is not a .engine file; loading it anyway.")
    else:
        print("Note: TensorRT .engine files are GPU/driver specific.")
        print("If this engine came from another PC and fails, rebuild it here with export_tensorrt_4060.py.")

    device = choose_device(args.device)

    print(f"Loading TensorRT model: {model_path}")
    from ultralytics import YOLO

    model = YOLO(str(model_path))

    print(f"Opening source: {args.source}")
    cap, source_name, pending_frame = open_capture(
        source,
        args.width,
        args.height,
        args.camera_scan,
        args.usb_name,
        args.fps,
        args.fourcc,
    )
    if cap is None:
        print("Camera/source could not be opened.")
        print("Check cameras with: python3 tensorrt_camera_test.py --list-cameras")
        print("Try all camera nodes with: python3 tensorrt_camera_test.py --source auto")
        return 1

    run_warmup(model, pending_frame, args, device)

    window_name = "TensorRT YOLO Segmentation Test"
    show_mask = False
    fps = 0.0
    timings = {"capture": 0.0, "infer": 0.0, "plot": 0.0, "mask": 0.0}
    last_time = time.time()

    print("Started. Press q or ESC to quit. Press m to toggle mask. Press s to save.")
    try:
        while True:
            capture_start = time.perf_counter()
            if pending_frame is None:
                ok, frame = cap.read()
                if not ok:
                    print("\nNo frame received from source.")
                    break
            else:
                frame = pending_frame
                pending_frame = None
            timings["capture"] = (time.perf_counter() - capture_start) * 1000.0

            raw_frame = frame.copy()
            inference_frame = apply_preprocess(frame, args.preprocess, args.gamma)

            infer_start = time.perf_counter()
            result = model.predict(
                source=inference_frame,
                conf=args.conf,
                imgsz=args.imgsz,
                device=device,
                verbose=False,
            )[0]
            timings["infer"] = (time.perf_counter() - infer_start) * 1000.0

            mask = None
            if args.fast:
                timings["plot"] = 0.0
                timings["mask"] = 0.0
                annotated = raw_frame
            else:
                plot_start = time.perf_counter()
                annotated = result.plot()
                timings["plot"] = (time.perf_counter() - plot_start) * 1000.0

                mask_start = time.perf_counter()
                mask = yolo_masks_to_binary(result, raw_frame.shape, args.min_area)
                timings["mask"] = (time.perf_counter() - mask_start) * 1000.0

            now = time.time()
            dt = now - last_time
            last_time = now
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps else 1.0 / dt

            draw_status(annotated, fps, timings, source_name, args)
            print(
                f"fps={fps:5.1f} cap={timings['capture']:5.1f}ms "
                f"infer={timings['infer']:6.1f}ms plot={timings['plot']:5.1f}ms "
                f"mask={timings['mask']:5.1f}ms masks={int(mask is not None and np.any(mask))}",
                end="\r",
                flush=True,
            )

            if args.headless:
                continue

            preview = annotated
            if show_mask and mask is not None:
                mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
                preview = np.hstack((annotated, mask_bgr))

            cv2.imshow(window_name, preview)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("m"):
                show_mask = not show_mask
            if key == ord("s"):
                save_frame(save_dir, raw_frame, annotated)
    except KeyboardInterrupt:
        print("\nStopped by user.")
    finally:
        cap.release()
        if not args.headless:
            cv2.destroyAllWindows()

    print("\nDone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
