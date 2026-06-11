import argparse
import glob
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = PROJECT_DIR / "yolo_camera_config.json"
DEFAULT_USB_NAME = "Logitech"
DEFAULT_CAMERA_WIDTH = 1280
DEFAULT_CAMERA_HEIGHT = 720
DEFAULT_CAMERA_FPS = 30
DEFAULT_CAMERA_FOURCC = "MJPG"
CONFIG_KEYS = (
    "source",
    "device",
    "conf",
    "imgsz",
    "width",
    "height",
    "fps",
    "fourcc",
    "camera_scan",
    "track",
    "usb_name",
    "roi_start",
    "min_area",
    "min_height",
    "kp",
    "fallback",
    "white_v_min",
    "white_s_max",
    "fallback_min_aspect",
    "fallback_max_width_ratio",
    "preprocess",
    "gamma",
    "exposure",
    "gain",
    "brightness",
    "contrast",
    "saturation",
    "focus",
    "wb_temperature",
    "auto_exposure",
    "auto_wb",
)
PREPROCESS_MODES = ("none", "clahe", "gamma", "both")
FALLBACK_MODES = ("none", "opencv")
LOCAL_ULTRALYTICS_DIR = PROJECT_DIR / ".ultralytics"
LOCAL_ULTRALYTICS_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(LOCAL_ULTRALYTICS_DIR))

from ultralytics import YOLO  # noqa: E402
from ultralytics.nn.modules import block as yolo_block  # noqa: E402
from ultralytics.nn.modules import head as yolo_head  # noqa: E402


if not hasattr(yolo_head, "Segment26"):
    yolo_head.Segment26 = yolo_head.Segment
if not hasattr(yolo_block, "Proto26"):
    yolo_block.Proto26 = yolo_block.Proto


def default_model_path() -> Path:
    """Pick the model file already present in the project folder."""
    candidates = [
        PROJECT_DIR / "segment.pt",
        PROJECT_DIR / "segmentation.pt",
        PROJECT_DIR / "best.pt",
    ]

    for path in candidates:
        if path.exists():
            return path

    return PROJECT_DIR / "segment.pt"


def parse_camera_source(source: str):
    if source.lower() in ("auto", "usb"):
        return source.lower()
    if source.isdigit():
        return int(source)
    return source


def normalize_on_off(value):
    if value is None or isinstance(value, bool):
        return value
    return value == "on"


def choose_device(requested_device: str) -> str:
    if requested_device != "auto":
        print(f"Using requested device: {requested_device}")
        return requested_device

    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        print(f"CUDA detected: {name}")
        return "cuda:0"

    print("CUDA is not available to PyTorch right now; running on CPU.")
    print("If this PC has an RTX 4060, fix/check the NVIDIA driver first: nvidia-smi")
    return "cpu"


def camera_name_matches(info: dict, name_filter: str) -> bool:
    if not name_filter:
        return True

    haystack = " ".join(
        str(info.get(key, "")) for key in ("path", "name", "sysfs")
    ).lower()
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


def set_camera_property(cap, prop_id: int, value, label: str) -> None:
    if value is None:
        return

    ok = cap.set(prop_id, value)
    actual = cap.get(prop_id)
    status = "ok" if ok else "not supported"
    print(f"Camera {label}: requested={value} actual={actual:.2f} ({status})")


def apply_camera_settings(cap, args) -> None:
    if args.auto_exposure is not None:
        # V4L2 commonly uses 1/3 for manual/auto; DirectShow cameras often use 0/1.
        exposure_value = 3 if args.auto_exposure else 1
        set_camera_property(cap, cv2.CAP_PROP_AUTO_EXPOSURE, exposure_value, "auto exposure")

    set_camera_property(cap, cv2.CAP_PROP_EXPOSURE, args.exposure, "exposure")
    set_camera_property(cap, cv2.CAP_PROP_GAIN, args.gain, "gain")
    set_camera_property(cap, cv2.CAP_PROP_BRIGHTNESS, args.brightness, "brightness")
    set_camera_property(cap, cv2.CAP_PROP_CONTRAST, args.contrast, "contrast")
    set_camera_property(cap, cv2.CAP_PROP_SATURATION, args.saturation, "saturation")
    set_camera_property(cap, cv2.CAP_PROP_FOCUS, args.focus, "focus")

    if args.auto_wb is not None:
        set_camera_property(cap, cv2.CAP_PROP_AUTO_WB, int(args.auto_wb), "auto white balance")
    set_camera_property(cap, cv2.CAP_PROP_WB_TEMPERATURE, args.wb_temperature, "white balance")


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


def load_config(args, parser: argparse.ArgumentParser) -> None:
    if args.no_config:
        return

    config_path = Path(args.config).expanduser()
    if not config_path.exists():
        return

    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"Could not load config {config_path}: {exc}")
        return

    for key in CONFIG_KEYS:
        if key not in config:
            continue

        current_value = getattr(args, key)
        default_value = parser.get_default(key)
        if current_value == default_value:
            setattr(args, key, config[key])

    print(f"Loaded YOLO camera config: {config_path}")


def save_config(args) -> None:
    config_path = Path(args.config).expanduser()
    config = {key: getattr(args, key) for key in CONFIG_KEYS}
    config_path.write_text(json.dumps(config, indent=2, sort_keys=True), encoding="utf-8")
    print(f"Saved YOLO camera config: {config_path}")


def noop(_value):
    pass


def create_tuning_window(args) -> None:
    cv2.namedWindow("YOLO Tuning", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("YOLO Tuning", 420, 220)
    cv2.createTrackbar("Conf x100", "YOLO Tuning", int(args.conf * 100), 100, noop)
    cv2.createTrackbar("Gamma x100", "YOLO Tuning", int(args.gamma * 100), 300, noop)
    cv2.createTrackbar(
        "Preprocess",
        "YOLO Tuning",
        PREPROCESS_MODES.index(args.preprocess),
        len(PREPROCESS_MODES) - 1,
        noop,
    )


def update_from_tuning_window(args) -> None:
    args.conf = max(0.01, cv2.getTrackbarPos("Conf x100", "YOLO Tuning") / 100.0)
    args.gamma = max(0.1, cv2.getTrackbarPos("Gamma x100", "YOLO Tuning") / 100.0)
    preprocess_index = cv2.getTrackbarPos("Preprocess", "YOLO Tuning")
    preprocess_index = int(np.clip(preprocess_index, 0, len(PREPROCESS_MODES) - 1))
    args.preprocess = PREPROCESS_MODES[preprocess_index]


def clean_binary_mask(mask):
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    return mask


def make_white_line_mask(roi, white_v_min: int, white_s_max: int):
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    lower = np.array([0, 0, white_v_min], dtype=np.uint8)
    upper = np.array([179, white_s_max, 255], dtype=np.uint8)
    return clean_binary_mask(cv2.inRange(hsv, lower, upper))


def keep_lane_like_components(
    mask,
    roi_top: int,
    min_area: float,
    min_height: int,
    min_aspect: float,
    max_width_ratio: float,
):
    height, width = mask.shape[:2]
    roi = mask[roi_top:height, :]
    contours, _ = cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filtered = np.zeros_like(mask)
    max_width = max(8, int(width * max_width_ratio))

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area:
            continue

        x, y, w, h = cv2.boundingRect(contour)
        aspect = h / max(w, 1)
        if h < min_height or w < 3:
            continue
        if w > max_width or aspect < min_aspect:
            continue

        shifted = contour.copy()
        shifted[:, :, 1] += roi_top
        cv2.drawContours(filtered, [shifted], -1, 255, -1)

    return clean_binary_mask(filtered)


def yolo_masks_to_binary(result, frame_shape, min_area: float):
    height, width = frame_shape[:2]
    mask = np.zeros((height, width), dtype=np.uint8)

    if result.masks is None:
        return yolo_boxes_to_binary(result, frame_shape, min_area)

    polygons = getattr(result.masks, "xy", None)
    if polygons:
        for polygon in polygons:
            points = np.asarray(polygon, dtype=np.int32)
            if len(points) < 3:
                continue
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


def find_track_target(mask, roi_top: int, min_area: float, min_height: int):
    height, width = mask.shape[:2]
    roi = mask[roi_top:height, :]
    contours, _ = cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area:
            continue

        x, y, w, h = cv2.boundingRect(contour)
        if h < min_height or w < 3:
            continue

        candidates.append(
            {
                "contour": contour,
                "area": area,
                "box": (x, y, w, h),
                "center_x": x + w / 2,
                "bottom_x": x + w / 2,
            }
        )

    if not candidates:
        return None

    candidates = sorted(candidates, key=lambda item: item["area"], reverse=True)[:6]
    candidates = sorted(candidates, key=lambda item: item["center_x"])

    left_side = [item for item in candidates if item["center_x"] < width / 2]
    right_side = [item for item in candidates if item["center_x"] >= width / 2]
    selected = []

    if left_side and right_side:
        left = max(left_side, key=lambda item: item["area"])
        right = max(right_side, key=lambda item: item["area"])
        selected = [left, right]
        target_x = int((left["center_x"] + right["center_x"]) / 2)
    elif len(candidates) >= 2:
        selected = [candidates[0], candidates[-1]]
        target_x = int((selected[0]["center_x"] + selected[1]["center_x"]) / 2)
    else:
        selected = [candidates[0]]
        target_x = int(candidates[0]["center_x"])

    all_points = np.vstack([item["contour"] for item in selected])
    moments = cv2.moments(all_points)
    if moments["m00"] == 0:
        center_y = int((height - roi_top) * 0.70)
    else:
        center_y = int(moments["m01"] / moments["m00"])

    vx, vy, _x0, _y0 = cv2.fitLine(all_points, cv2.DIST_L2, 0, 0.01, 0.01).flatten()
    angle = float(np.degrees(np.arctan2(vy, vx)))

    return {
        "contours": [item["contour"] for item in selected],
        "center": (int(np.clip(target_x, 0, width - 1)), center_y),
        "target_x": int(np.clip(target_x, 0, width - 1)),
        "area": sum(item["area"] for item in selected),
        "angle": angle,
    }


def draw_tracking_overlay(frame, mask, roi_top: int, detection, steering: float, source_name: str):
    height, width = frame.shape[:2]
    frame_center_x = width // 2

    if mask is not None and np.any(mask):
        color_mask = np.zeros_like(frame)
        color_mask[:, :, 1] = mask
        cv2.addWeighted(color_mask, 0.30, frame, 1.0, 0, dst=frame)

    cv2.rectangle(frame, (0, roi_top), (width - 1, height - 1), (0, 180, 255), 2)
    cv2.line(frame, (frame_center_x, roi_top), (frame_center_x, height), (255, 0, 0), 2)

    if detection is None:
        cv2.putText(
            frame,
            "line lost",
            (20, 118),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )
        return

    shifted_contours = []
    for contour in detection["contours"]:
        shifted = contour.copy()
        shifted[:, :, 1] += roi_top
        shifted_contours.append(shifted)
    cv2.drawContours(frame, shifted_contours, -1, (0, 255, 0), 2)

    cx, cy = detection["center"]
    cy += roi_top
    cv2.circle(frame, (cx, cy), 8, (0, 0, 255), -1)
    cv2.line(frame, (frame_center_x, cy), (cx, cy), (0, 0, 255), 2)

    cv2.putText(
        frame,
        f"error={steering:+.2f}",
        (20, 112),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"angle={detection['angle']:.1f} area={detection['area']:.0f} source={source_name}",
        (20, 146),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )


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
        "sysfs": real_device_path,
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
    if not unique:
        print("No camera candidates were found.")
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
        if isinstance(candidate, int):
            cap = cv2.VideoCapture(candidate, cv2.CAP_V4L2)
        elif str(candidate).startswith("/dev/video"):
            cap = cv2.VideoCapture(candidate, cv2.CAP_V4L2)
        else:
            cap = cv2.VideoCapture(candidate)

        if isinstance(candidate, int) or str(candidate).startswith("/dev/video"):
            configure_capture_format(cap, width, height, fps, fourcc)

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
        description="Run YOLO segmentation from a USB camera or video source."
    )
    parser.add_argument(
        "--model",
        default=str(default_model_path()),
        help="Path to the YOLO segmentation model. Default: segment.pt",
    )
    parser.add_argument(
        "--source",
        default="usb",
        help="Camera source: usb, auto, camera index, or video path. Default: usb",
    )
    parser.add_argument(
        "--usb-name",
        default=DEFAULT_USB_NAME,
        help=f"Use only USB cameras whose device name/path contains this text. Default: {DEFAULT_USB_NAME}",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold. Default: 0.25",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Inference image size. Default: 640",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Inference device, for example cpu, 0, cuda:0, or auto. Default: auto",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=DEFAULT_CAMERA_WIDTH,
        help=f"Requested camera width. Default: {DEFAULT_CAMERA_WIDTH}",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=DEFAULT_CAMERA_HEIGHT,
        help=f"Requested camera height. Default: {DEFAULT_CAMERA_HEIGHT}",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=DEFAULT_CAMERA_FPS,
        help=f"Requested camera FPS. Default: {DEFAULT_CAMERA_FPS}",
    )
    parser.add_argument(
        "--fourcc",
        default=DEFAULT_CAMERA_FOURCC,
        help=f"Requested camera pixel format. Default: {DEFAULT_CAMERA_FOURCC}",
    )
    parser.add_argument(
        "--save-dir",
        default=str(PROJECT_DIR / "captures"),
        help="Folder used when pressing s to save frames.",
    )
    parser.add_argument(
        "--no-track",
        dest="track",
        action="store_false",
        help="Only show YOLO annotations; do not calculate lane tracking output.",
    )
    parser.set_defaults(track=True)
    parser.add_argument(
        "--roi-start",
        type=float,
        default=0.55,
        help="Top of the tracking ROI as frame-height ratio. Default: 0.55",
    )
    parser.add_argument(
        "--min-area",
        type=float,
        default=500.0,
        help="Minimum mask contour area accepted as a line. Default: 500",
    )
    parser.add_argument(
        "--min-height",
        type=int,
        default=20,
        help="Minimum mask contour height inside the ROI. Default: 20",
    )
    parser.add_argument(
        "--kp",
        type=float,
        default=0.75,
        help="Proportional gain for steering output. Default: 0.75",
    )
    parser.add_argument(
        "--fallback",
        choices=FALLBACK_MODES,
        default="opencv",
        help="Fallback when YOLO segmentation has no usable mask. Default: opencv",
    )
    parser.add_argument(
        "--white-v-min",
        type=int,
        default=145,
        help="OpenCV fallback minimum HSV value for white line detection. Default: 145",
    )
    parser.add_argument(
        "--white-s-max",
        type=int,
        default=85,
        help="OpenCV fallback maximum HSV saturation for white line detection. Default: 85",
    )
    parser.add_argument(
        "--fallback-min-aspect",
        type=float,
        default=1.35,
        help="OpenCV fallback keeps contours taller than this height/width ratio. Default: 1.35",
    )
    parser.add_argument(
        "--fallback-max-width-ratio",
        type=float,
        default=0.10,
        help="OpenCV fallback rejects contours wider than this frame-width ratio. Default: 0.10",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without an OpenCV preview window.",
    )
    parser.add_argument(
        "--camera-scan",
        type=int,
        default=10,
        help="Highest camera index to try when --source auto is used. Default: 10",
    )
    parser.add_argument(
        "--preprocess",
        choices=PREPROCESS_MODES,
        default="none",
        help="Image preprocessing before YOLO inference. Default: none",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=1.0,
        help="Gamma value used by --preprocess gamma/both. Default: 1.0",
    )
    parser.add_argument("--exposure", type=float, default=None)
    parser.add_argument("--gain", type=float, default=None)
    parser.add_argument("--brightness", type=float, default=None)
    parser.add_argument("--contrast", type=float, default=None)
    parser.add_argument("--saturation", type=float, default=None)
    parser.add_argument("--focus", type=float, default=None)
    parser.add_argument("--wb-temperature", type=float, default=None)
    parser.add_argument(
        "--auto-exposure",
        choices=("on", "off"),
        default=None,
        help="Turn camera auto exposure on/off if supported.",
    )
    parser.add_argument(
        "--auto-wb",
        choices=("on", "off"),
        default=None,
        help="Turn camera auto white balance on/off if supported.",
    )
    parser.add_argument(
        "--tune",
        action="store_true",
        help="Open live YOLO/preprocess tuning sliders.",
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG_PATH),
        help="YOLO/camera config JSON path. Default: yolo_camera_config.json",
    )
    parser.add_argument(
        "--no-config",
        action="store_true",
        help="Do not load a saved YOLO/camera config.",
    )
    parser.add_argument(
        "--list-cameras",
        action="store_true",
        help="List /dev/video* devices and exit.",
    )
    return parser


def draw_status(frame, fps: float, source_name: str, args, steering=None, track_source="none") -> None:
    text = f"FPS: {fps:.1f} | Source: {source_name} | q: quit | m: mask | s: frame | c: config"
    cv2.rectangle(frame, (10, 10), (980, 88), (0, 0, 0), -1)
    cv2.putText(
        frame,
        text,
        (20, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"conf={args.conf:.2f} preprocess={args.preprocess} gamma={args.gamma:.2f}",
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    if steering is not None:
        cv2.putText(
            frame,
            f"track={track_source} steering={steering:+.2f}",
            (520, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )


def save_frames(save_dir: Path, raw_frame, annotated_frame) -> None:
    save_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    raw_path = save_dir / f"{stamp}_raw.jpg"
    annotated_path = save_dir / f"{stamp}_segmentation.jpg"

    cv2.imwrite(str(raw_path), raw_frame)
    cv2.imwrite(str(annotated_path), annotated_frame)
    print(f"Saved: {raw_path}")
    print(f"Saved: {annotated_path}")


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    load_config(args, parser)
    args.auto_exposure = normalize_on_off(args.auto_exposure)
    args.auto_wb = normalize_on_off(args.auto_wb)

    model_path = Path(args.model).expanduser().resolve()
    save_dir = Path(args.save_dir).expanduser().resolve()
    source = parse_camera_source(str(args.source))

    if args.list_cameras:
        print_video_devices()
        return 0

    if not model_path.exists():
        print(f"Model not found: {model_path}")
        return 1

    device = choose_device(args.device)

    print(f"Loading model: {model_path}")
    model = YOLO(str(model_path))

    print(f"Opening source: {args.source}")
    cap, source_name, first_frame = open_capture(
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
        if source == "usb":
            print("No readable Logitech/USB camera was found.")
            print("Check devices with: python3 main.py --list-cameras")
            print("Or allow all cameras with: python3 main.py --source auto")
        else:
            print("Check that the camera is connected and visible as /dev/video*.")
            print("You can also try a fixed index, for example: python3 main.py --source 0")
        return 1
    apply_camera_settings(cap, args)

    window_name = "YOLO Segmentation - USB Camera"
    last_time = time.time()
    fps = 0.0
    pending_frame = first_frame
    if args.tune:
        create_tuning_window(args)

    show_mask = False
    print("Started. Press q or ESC to quit. Press s to save a frame. Press c to save config. Press m to show mask.")
    try:
        while True:
            if args.tune:
                update_from_tuning_window(args)

            if pending_frame is None:
                ok, frame = cap.read()
                if not ok:
                    print("No frame received from source.")
                    break
            else:
                frame = pending_frame
                pending_frame = None

            raw_frame = frame.copy()
            inference_frame = apply_preprocess(frame, args.preprocess, args.gamma)
            predict_kwargs = {
                "source": inference_frame,
                "conf": args.conf,
                "imgsz": args.imgsz,
                "device": device,
                "verbose": False,
            }

            results = model.predict(**predict_kwargs)
            result = results[0]

            steering = None
            track_source = "off"
            tracking_mask = None
            if args.track:
                roi_top = int(frame.shape[0] * args.roi_start)
                yolo_mask = yolo_masks_to_binary(result, raw_frame.shape, args.min_area)
                detection = find_track_target(yolo_mask, roi_top, args.min_area, args.min_height)
                tracking_mask = yolo_mask
                track_source = "yolo"

                if detection is None and args.fallback == "opencv":
                    fallback_mask = np.zeros(raw_frame.shape[:2], dtype=np.uint8)
                    roi = raw_frame[roi_top:raw_frame.shape[0], :]
                    fallback_mask[roi_top:raw_frame.shape[0], :] = make_white_line_mask(
                        roi,
                        args.white_v_min,
                        args.white_s_max,
                    )
                    fallback_mask = keep_lane_like_components(
                        fallback_mask,
                        roi_top,
                        args.min_area,
                        args.min_height,
                        args.fallback_min_aspect,
                        args.fallback_max_width_ratio,
                    )
                    detection = find_track_target(
                        fallback_mask,
                        roi_top,
                        args.min_area,
                        args.min_height,
                    )
                    if detection is not None:
                        tracking_mask = fallback_mask
                        track_source = "opencv"

                steering = 0.0
                if detection is not None:
                    cx = detection["target_x"]
                    normalized_error = (cx - (raw_frame.shape[1] / 2)) / (raw_frame.shape[1] / 2)
                    steering = float(np.clip(args.kp * normalized_error, -1.0, 1.0))
                else:
                    track_source = "lost"

                annotated = raw_frame.copy()
                draw_tracking_overlay(
                    annotated,
                    tracking_mask,
                    roi_top,
                    detection,
                    steering,
                    track_source,
                )
            else:
                annotated = result.plot()

            now = time.time()
            dt = now - last_time
            last_time = now
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps else 1.0 / dt

            draw_status(annotated, fps, source_name, args, steering, track_source)

            if args.headless:
                continue

            preview = annotated
            if show_mask and tracking_mask is not None:
                mask_bgr = cv2.cvtColor(tracking_mask, cv2.COLOR_GRAY2BGR)
                preview = np.hstack((annotated, mask_bgr))

            cv2.imshow(window_name, preview)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("s"):
                save_frames(save_dir, raw_frame, annotated)
            if key == ord("c"):
                save_config(args)
            if key == ord("m"):
                show_mask = not show_mask

    except KeyboardInterrupt:
        print("Stopped by user.")
    finally:
        cap.release()
        if not args.headless:
            cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
