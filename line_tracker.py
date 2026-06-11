import argparse
import glob
import json
import time
from pathlib import Path

import cv2
import numpy as np


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = PROJECT_DIR / "white_stripe_config.json"
DEFAULT_USB_NAME = "Logitech"
DEFAULT_CAMERA_WIDTH = 1280
DEFAULT_CAMERA_HEIGHT = 720
DEFAULT_CAMERA_FPS = 30
DEFAULT_CAMERA_FOURCC = "MJPG"
CONFIG_KEYS = (
    "source",
    "usb_name",
    "width",
    "height",
    "fps",
    "fourcc",
    "camera_scan",
    "detector",
    "line",
    "mode",
    "roi_start",
    "min_area",
    "kp",
    "white_v_min",
    "white_s_max",
    "min_height",
    "canny_low",
    "canny_high",
    "hough_threshold",
    "hough_min_line",
    "hough_max_gap",
    "min_abs_slope",
)


def parse_source(source: str):
    source = source.lower() if isinstance(source, str) else source
    if source in ("usb", "auto"):
        return source
    if isinstance(source, str) and source.isdigit():
        return int(source)
    return source


def video_device_info(device_path: str) -> dict:
    device_name = Path(device_path).name
    sysfs_dir = Path("/sys/class/video4linux") / device_name

    try:
        name = (sysfs_dir / "name").read_text(encoding="utf-8").strip()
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
    if source not in ("usb", "auto"):
        return [source]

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

    candidates = []
    for info in devices:
        kind = "USB" if info["is_usb"] else "internal/other"
        print(f"Found {kind} camera node: {info['path']} ({info['name']})")
        candidates.append(info["path"])

    if source == "auto" or not candidates:
        candidates.extend(range(max_index + 1))

    return candidates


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


def set_camera_property(cap, prop_id: int, value, label: str) -> None:
    if value is None:
        return

    ok = cap.set(prop_id, value)
    actual = cap.get(prop_id)
    status = "ok" if ok else "not supported"
    print(f"Camera {label}: requested={value} actual={actual:.2f} ({status})")


def apply_camera_settings(cap, args) -> None:
    if args.auto_exposure is not None:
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="OpenCV line tracker.")
    parser.add_argument(
        "--source",
        default="usb",
        help="Camera source: usb, auto, camera index, or video path. Default: usb",
    )
    parser.add_argument(
        "--usb-name",
        default=DEFAULT_USB_NAME,
        help=f"Prefer cameras whose device name/path contains this text. Default: {DEFAULT_USB_NAME}",
    )
    parser.add_argument("--width", type=int, default=DEFAULT_CAMERA_WIDTH)
    parser.add_argument("--height", type=int, default=DEFAULT_CAMERA_HEIGHT)
    parser.add_argument("--fps", type=int, default=DEFAULT_CAMERA_FPS)
    parser.add_argument("--fourcc", default=DEFAULT_CAMERA_FOURCC)
    parser.add_argument(
        "--detector",
        choices=("edge", "mask"),
        default="edge",
        help="White stripe detector: Canny/Hough edge detector or HSV mask. Default: edge",
    )
    parser.add_argument(
        "--line",
        choices=("dark", "light", "white"),
        default="white",
        help="Line color mode. Default: white",
    )
    parser.add_argument(
        "--mode",
        choices=("single", "pair"),
        default="pair",
        help="Track one line or the center between two lines. Default: pair",
    )
    parser.add_argument(
        "--roi-start",
        type=float,
        default=0.55,
        help="Top of the tracking ROI as frame-height ratio. Default: 0.55",
    )
    parser.add_argument(
        "--min-area",
        type=float,
        default=700.0,
        help="Minimum contour area accepted as the line. Default: 700",
    )
    parser.add_argument(
        "--min-height",
        type=int,
        default=25,
        help="Minimum stripe contour height in the ROI. Default: 25",
    )
    parser.add_argument(
        "--kp",
        type=float,
        default=0.75,
        help="Proportional gain for steering output. Default: 0.75",
    )
    parser.add_argument(
        "--camera-scan",
        type=int,
        default=10,
        help="Highest camera index to try when --source auto is used. Default: 10",
    )
    parser.add_argument(
        "--list-cameras",
        action="store_true",
        help="List /dev/video* devices and exit.",
    )
    parser.add_argument(
        "--tune",
        action="store_true",
        help="Open live white-stripe tuning sliders.",
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG_PATH),
        help="White stripe config JSON path. Default: white_stripe_config.json",
    )
    parser.add_argument(
        "--no-config",
        action="store_true",
        help="Do not load a saved white stripe config.",
    )
    parser.add_argument(
        "--white-v-min",
        type=int,
        default=145,
        help="Minimum HSV value for white line detection. Default: 145",
    )
    parser.add_argument(
        "--white-s-max",
        type=int,
        default=85,
        help="Maximum HSV saturation for white line detection. Default: 85",
    )
    parser.add_argument("--canny-low", type=int, default=60)
    parser.add_argument("--canny-high", type=int, default=160)
    parser.add_argument("--hough-threshold", type=int, default=35)
    parser.add_argument("--hough-min-line", type=int, default=45)
    parser.add_argument("--hough-max-gap", type=int, default=45)
    parser.add_argument(
        "--min-abs-slope",
        type=float,
        default=0.20,
        help="Reject nearly horizontal Hough segments. Default: 0.20",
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
    return parser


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

    print(f"Loaded white stripe config: {config_path}")


def save_config(args) -> None:
    config_path = Path(args.config).expanduser()
    config = {key: getattr(args, key) for key in CONFIG_KEYS}
    config_path.write_text(json.dumps(config, indent=2, sort_keys=True), encoding="utf-8")
    print(f"Saved white stripe config: {config_path}")


def noop(_value):
    pass


def create_tuning_window(args) -> None:
    cv2.namedWindow("White Stripe Tuning", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("White Stripe Tuning", 460, 430)
    cv2.createTrackbar("V min", "White Stripe Tuning", int(args.white_v_min), 255, noop)
    cv2.createTrackbar("S max", "White Stripe Tuning", int(args.white_s_max), 255, noop)
    cv2.createTrackbar("ROI %", "White Stripe Tuning", int(args.roi_start * 100), 90, noop)
    cv2.createTrackbar("Min area x100", "White Stripe Tuning", int(args.min_area / 100), 500, noop)
    cv2.createTrackbar("Min height", "White Stripe Tuning", int(args.min_height), 300, noop)
    cv2.createTrackbar("Kp x100", "White Stripe Tuning", int(args.kp * 100), 300, noop)
    cv2.createTrackbar("Detector", "White Stripe Tuning", 0 if args.detector == "edge" else 1, 1, noop)
    cv2.createTrackbar("Canny low", "White Stripe Tuning", int(args.canny_low), 255, noop)
    cv2.createTrackbar("Canny high", "White Stripe Tuning", int(args.canny_high), 255, noop)
    cv2.createTrackbar("Hough th", "White Stripe Tuning", int(args.hough_threshold), 200, noop)
    cv2.createTrackbar("Hough min", "White Stripe Tuning", int(args.hough_min_line), 400, noop)
    cv2.createTrackbar("Hough gap", "White Stripe Tuning", int(args.hough_max_gap), 300, noop)
    cv2.createTrackbar("Slope x100", "White Stripe Tuning", int(args.min_abs_slope * 100), 200, noop)


def update_from_tuning_window(args) -> None:
    args.white_v_min = cv2.getTrackbarPos("V min", "White Stripe Tuning")
    args.white_s_max = cv2.getTrackbarPos("S max", "White Stripe Tuning")
    args.roi_start = max(0.05, cv2.getTrackbarPos("ROI %", "White Stripe Tuning") / 100.0)
    args.min_area = max(1.0, cv2.getTrackbarPos("Min area x100", "White Stripe Tuning") * 100.0)
    args.min_height = max(1, cv2.getTrackbarPos("Min height", "White Stripe Tuning"))
    args.kp = cv2.getTrackbarPos("Kp x100", "White Stripe Tuning") / 100.0
    args.detector = "edge" if cv2.getTrackbarPos("Detector", "White Stripe Tuning") == 0 else "mask"
    args.canny_low = cv2.getTrackbarPos("Canny low", "White Stripe Tuning")
    args.canny_high = max(args.canny_low + 1, cv2.getTrackbarPos("Canny high", "White Stripe Tuning"))
    args.hough_threshold = max(1, cv2.getTrackbarPos("Hough th", "White Stripe Tuning"))
    args.hough_min_line = max(1, cv2.getTrackbarPos("Hough min", "White Stripe Tuning"))
    args.hough_max_gap = cv2.getTrackbarPos("Hough gap", "White Stripe Tuning")
    args.min_abs_slope = cv2.getTrackbarPos("Slope x100", "White Stripe Tuning") / 100.0


def make_line_mask(roi, line_mode: str, white_v_min: int = 145, white_s_max: int = 85):
    if line_mode == "white":
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        lower = np.array([0, 0, white_v_min], dtype=np.uint8)
        upper = np.array([179, white_s_max, 255], dtype=np.uint8)
        mask = cv2.inRange(hsv, lower, upper)
    else:
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (7, 7), 0)
        threshold_type = cv2.THRESH_BINARY_INV if line_mode == "dark" else cv2.THRESH_BINARY
        _, mask = cv2.threshold(gray, 0, 255, threshold_type | cv2.THRESH_OTSU)

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    return mask


def make_edge_image(roi, args):
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(gray, args.canny_low, args.canny_high)

    if args.line == "white":
        white_mask = make_line_mask(roi, "white", args.white_v_min, args.white_s_max)
        kernel = np.ones((9, 9), np.uint8)
        white_mask = cv2.dilate(white_mask, kernel, iterations=1)
        edges = cv2.bitwise_and(edges, white_mask)

    return edges


def find_line(mask, min_area: float):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = [cnt for cnt in contours if cv2.contourArea(cnt) >= min_area]
    if not contours:
        return None

    contour = max(contours, key=cv2.contourArea)
    moments = cv2.moments(contour)
    if moments["m00"] == 0:
        return None

    cx = int(moments["m10"] / moments["m00"])
    cy = int(moments["m01"] / moments["m00"])
    area = cv2.contourArea(contour)

    vx, vy, x0, y0 = cv2.fitLine(contour, cv2.DIST_L2, 0, 0.01, 0.01).flatten()
    angle = float(np.degrees(np.arctan2(vy, vx)))

    return {
        "contours": [contour],
        "center": (cx, cy),
        "target_x": cx,
        "area": area,
        "angle": angle,
    }


def find_line_pair(mask, min_area: float, min_height: int):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area:
            continue

        x, y, w, h = cv2.boundingRect(contour)
        if h < min_height or w < 5:
            continue

        candidates.append(
            {
                "contour": contour,
                "area": area,
                "box": (x, y, w, h),
                "center_x": x + w / 2,
            }
        )

    if not candidates:
        return None

    candidates = sorted(candidates, key=lambda item: item["area"], reverse=True)[:4]
    candidates = sorted(candidates, key=lambda item: item["center_x"])

    if len(candidates) >= 2:
        left = candidates[0]
        right = candidates[-1]
        selected = [left, right]
        target_x = int((left["center_x"] + right["center_x"]) / 2)
    else:
        selected = [candidates[0]]
        target_x = int(candidates[0]["center_x"])

    total_area = sum(item["area"] for item in selected)
    all_points = np.vstack([item["contour"] for item in selected])
    moments = cv2.moments(all_points)
    if moments["m00"] == 0:
        center_y = int(mask.shape[0] * 0.55)
    else:
        center_y = int(moments["m01"] / moments["m00"])

    vx, vy, x0, y0 = cv2.fitLine(all_points, cv2.DIST_L2, 0, 0.01, 0.01).flatten()
    angle = float(np.degrees(np.arctan2(vy, vx)))

    return {
        "contours": [item["contour"] for item in selected],
        "lines": [],
        "center": (target_x, center_y),
        "target_x": target_x,
        "area": total_area,
        "angle": angle,
    }


def hough_line_candidates(edges, args):
    raw_lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180,
        threshold=args.hough_threshold,
        minLineLength=args.hough_min_line,
        maxLineGap=args.hough_max_gap,
    )
    if raw_lines is None:
        return []

    height, width = edges.shape[:2]
    candidates = []
    for line in raw_lines[:, 0, :]:
        x1, y1, x2, y2 = [int(value) for value in line]
        dx = x2 - x1
        dy = y2 - y1
        length = float(np.hypot(dx, dy))
        if length < args.hough_min_line:
            continue
        if dx == 0:
            slope = 999.0
        else:
            slope = dy / dx
        if abs(slope) < args.min_abs_slope:
            continue

        bottom_y = height - 1
        if abs(dy) > 1:
            bottom_x = x1 + (bottom_y - y1) * dx / dy
        else:
            bottom_x = (x1 + x2) / 2

        if bottom_x < -width * 0.25 or bottom_x > width * 1.25:
            continue

        candidates.append(
            {
                "line": (x1, y1, x2, y2),
                "bottom_x": float(bottom_x),
                "length": length,
                "slope": float(slope),
            }
        )

    return candidates


def weighted_average_line(candidates):
    if not candidates:
        return None

    weights = np.array([item["length"] for item in candidates], dtype=np.float32)
    weights = weights / max(float(weights.sum()), 1e-6)
    coords = np.array([item["line"] for item in candidates], dtype=np.float32)
    line = (coords * weights[:, None]).sum(axis=0)
    bottom_x = float(sum(item["bottom_x"] * weight for item, weight in zip(candidates, weights)))
    slope = float(sum(item["slope"] * weight for item, weight in zip(candidates, weights)))
    return {
        "line": tuple(int(round(value)) for value in line),
        "bottom_x": bottom_x,
        "slope": slope,
        "length": float(sum(item["length"] for item in candidates)),
    }


def find_line_pair_hough(edges, args):
    candidates = hough_line_candidates(edges, args)
    if not candidates:
        return None

    width = edges.shape[1]
    left_candidates = [item for item in candidates if item["bottom_x"] < width / 2]
    right_candidates = [item for item in candidates if item["bottom_x"] >= width / 2]

    left = weighted_average_line(left_candidates)
    right = weighted_average_line(right_candidates)

    selected = []
    if left is not None:
        selected.append(left)
    if right is not None:
        selected.append(right)

    if not selected:
        return None

    if left is not None and right is not None:
        target_x = int((left["bottom_x"] + right["bottom_x"]) / 2)
    else:
        # If only one stripe is visible, keep a conservative target based on that stripe.
        visible = selected[0]
        offset = width * 0.28
        target_x = int(visible["bottom_x"] + offset if visible["bottom_x"] < width / 2 else visible["bottom_x"] - offset)

    target_x = int(np.clip(target_x, 0, width - 1))
    target_y = edges.shape[0] - 1
    average_slope = float(sum(item["slope"] for item in selected) / len(selected))
    angle = float(np.degrees(np.arctan(average_slope)))

    return {
        "contours": [],
        "lines": [item["line"] for item in selected],
        "center": (target_x, target_y),
        "target_x": target_x,
        "area": sum(item["length"] for item in selected),
        "angle": angle,
    }


def draw_tracker(frame, roi_top: int, detection, steering: float, fps: float, source: str):
    height, width = frame.shape[:2]
    frame_center_x = width // 2

    cv2.line(frame, (frame_center_x, roi_top), (frame_center_x, height), (255, 0, 0), 2)
    cv2.rectangle(frame, (0, roi_top), (width - 1, height - 1), (0, 180, 255), 2)

    if detection is not None:
        contours = []
        for contour in detection["contours"]:
            shifted = contour.copy()
            shifted[:, :, 1] += roi_top
            contours.append(shifted)

        cx, cy = detection["center"]
        cy += roi_top

        if contours:
            cv2.drawContours(frame, contours, -1, (0, 255, 0), 2)

        for x1, y1, x2, y2 in detection.get("lines", []):
            cv2.line(
                frame,
                (x1, y1 + roi_top),
                (x2, y2 + roi_top),
                (0, 255, 0),
                4,
                cv2.LINE_AA,
            )

        cv2.circle(frame, (cx, cy), 8, (0, 0, 255), -1)
        cv2.line(frame, (frame_center_x, cy), (cx, cy), (0, 0, 255), 2)
        cv2.putText(
            frame,
            f"error={steering:+.2f}",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"angle={detection['angle']:.1f} area={detection['area']:.0f}",
            (20, 115),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
    else:
        cv2.putText(
            frame,
            "line lost",
            (20, 85),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )

    cv2.rectangle(frame, (10, 10), (680, 48), (0, 0, 0), -1)
    cv2.putText(
        frame,
        f"FPS: {fps:.1f} | Source: {source} | q: quit | m: mask | s: save",
        (20, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    load_config(args, parser)

    if args.auto_exposure is not None:
        args.auto_exposure = args.auto_exposure == "on"
    if args.auto_wb is not None:
        args.auto_wb = args.auto_wb == "on"

    if args.list_cameras:
        print_video_devices()
        return 0

    source = parse_source(args.source)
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
        if source == "usb":
            print("No readable Logitech/USB camera was found.")
            print("Check devices with: python3 line_tracker.py --list-cameras")
        return 1
    apply_camera_settings(cap, args)

    show_mask = False
    fps = 0.0
    last_time = time.time()
    if args.tune:
        create_tuning_window(args)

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

            height, width = frame.shape[:2]
            roi_top = int(height * args.roi_start)
            roi = frame[roi_top:height, :]

            mask = make_line_mask(roi, args.line, args.white_v_min, args.white_s_max)
            edges = make_edge_image(roi, args)
            if args.detector == "edge":
                if args.mode == "pair":
                    detection = find_line_pair_hough(edges, args)
                else:
                    detection = find_line_pair_hough(edges, args)
            elif args.mode == "pair":
                detection = find_line_pair(mask, args.min_area, args.min_height)
            else:
                detection = find_line(mask, args.min_area)

            steering = 0.0
            if detection is not None:
                cx = detection["target_x"]
                normalized_error = (cx - (width / 2)) / (width / 2)
                steering = float(np.clip(args.kp * normalized_error, -1.0, 1.0))

            now = time.time()
            dt = now - last_time
            last_time = now
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps else 1.0 / dt

            overlay = frame.copy()
            draw_tracker(overlay, roi_top, detection, steering, fps, source_name)

            if show_mask:
                debug_image = edges if args.detector == "edge" else mask
                mask_bgr = cv2.cvtColor(debug_image, cv2.COLOR_GRAY2BGR)
                mask_full = np.zeros_like(overlay)
                mask_full[roi_top:height, :] = mask_bgr
                preview = np.hstack((overlay, mask_full))
            else:
                preview = overlay

            cv2.imshow("OpenCV Line Tracker", preview)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("m"):
                show_mask = not show_mask
            if key == ord("s"):
                save_config(args)

    except KeyboardInterrupt:
        print("Stopped by user.")
    finally:
        cap.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
