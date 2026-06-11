import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from main import (
    DEFAULT_CAMERA_FOURCC,
    DEFAULT_CAMERA_FPS,
    DEFAULT_CAMERA_HEIGHT,
    DEFAULT_CAMERA_WIDTH,
    DEFAULT_USB_NAME,
    apply_preprocess,
    choose_device,
    default_model_path,
    open_capture,
    parse_camera_source,
    yolo_masks_to_binary,
)
from ultralytics import YOLO


@dataclass
class LaneState:
    lane_width_px: float | None = None
    last_target_x: float | None = None
    last_plan_target_x: float | None = None
    last_steering: float = 0.0
    last_throttle: float | None = None
    missing_frames: int = 0
    mode: str = "lost"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Lane follower from YOLO segmentation masks.")
    parser.add_argument("--model", default=str(default_model_path()))
    parser.add_argument("--source", default="usb")
    parser.add_argument("--usb-name", default=DEFAULT_USB_NAME)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--width", type=int, default=DEFAULT_CAMERA_WIDTH)
    parser.add_argument("--height", type=int, default=DEFAULT_CAMERA_HEIGHT)
    parser.add_argument("--fps", type=int, default=DEFAULT_CAMERA_FPS)
    parser.add_argument("--fourcc", default=DEFAULT_CAMERA_FOURCC)
    parser.add_argument("--camera-scan", type=int, default=10)
    parser.add_argument("--preprocess", choices=("none", "clahe", "gamma", "both"), default="none")
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--roi-start", type=float, default=0.48)
    parser.add_argument("--min-area", type=float, default=250.0)
    parser.add_argument("--min-height", type=int, default=25)
    parser.add_argument("--default-lane-width-ratio", type=float, default=0.34)
    parser.add_argument("--kp", type=float, default=0.85)
    parser.add_argument("--curve-gain", type=float, default=0.35)
    parser.add_argument("--smooth", type=float, default=0.72)
    parser.add_argument("--steering-smooth", type=float, default=0.58)
    parser.add_argument("--throttle-smooth", type=float, default=0.45)
    parser.add_argument("--lost-decay", type=float, default=0.88)
    parser.add_argument("--base-throttle", type=float, default=0.25)
    parser.add_argument("--min-throttle", type=float, default=0.20)
    parser.add_argument("--steer-throttle-drop", type=float, default=0.10)
    parser.add_argument("--curve-throttle-drop", type=float, default=0.04)
    parser.add_argument("--perspective", choices=("on", "off"), default="on")
    parser.add_argument("--perspective-top-width", type=float, default=0.32)
    parser.add_argument("--perspective-bottom-width", type=float, default=0.88)
    parser.add_argument("--lookahead-ratio", type=float, default=0.78)
    parser.add_argument("--headless", action="store_true")
    return parser


def contour_features(mask, roi_top: int, min_area: float, min_height: int):
    height, width = mask.shape[:2]
    roi = mask[roi_top:height, :]
    contours, _ = cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    features = []

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area:
            continue

        x, y, w, h = cv2.boundingRect(contour)
        if h < min_height or w < 3:
            continue

        moments = cv2.moments(contour)
        if moments["m00"] == 0:
            center_x = x + w / 2
            center_y = y + h / 2
        else:
            center_x = moments["m10"] / moments["m00"]
            center_y = moments["m01"] / moments["m00"]

        vx, vy, _x0, _y0 = cv2.fitLine(contour, cv2.DIST_L2, 0, 0.01, 0.01).flatten()
        angle = float(np.degrees(np.arctan2(vy, vx)))
        global_contour = contour.copy()
        global_contour[:, :, 1] += roi_top

        features.append(
            {
                "contour": global_contour,
                "area": float(area),
                "box": (x, y + roi_top, w, h),
                "center_x": float(center_x),
                "center_y": float(center_y + roi_top),
                "bottom_x": float(x + w / 2),
                "angle": angle,
            }
        )

    return sorted(features, key=lambda item: item["area"], reverse=True)


def choose_lanes(features, frame_width: int, last_target_x: float | None):
    if not features:
        return None, None

    center_ref = last_target_x if last_target_x is not None else frame_width / 2
    useful = sorted(features[:6], key=lambda item: item["center_x"])
    left_items = [item for item in useful if item["center_x"] < center_ref]
    right_items = [item for item in useful if item["center_x"] >= center_ref]

    left = max(left_items, key=lambda item: item["area"]) if left_items else None
    right = max(right_items, key=lambda item: item["area"]) if right_items else None

    if left is None and right is None:
        best = max(useful, key=lambda item: item["area"])
        if best["center_x"] < frame_width / 2:
            left = best
        else:
            right = best

    return left, right


def perspective_matrices(width: int, height: int, args):
    roi_top = int(height * args.roi_start)
    center_x = width / 2.0
    top_half = width * float(np.clip(args.perspective_top_width, 0.10, 0.95)) / 2.0
    bottom_half = width * float(np.clip(args.perspective_bottom_width, 0.20, 0.98)) / 2.0
    bottom_half = max(bottom_half, top_half + 1.0)
    bottom_y = height - 1.0

    src = np.float32(
        [
            [center_x - top_half, roi_top],
            [center_x + top_half, roi_top],
            [center_x + bottom_half, bottom_y],
            [center_x - bottom_half, bottom_y],
        ]
    )
    dst = np.float32(
        [
            [center_x - bottom_half, roi_top],
            [center_x + bottom_half, roi_top],
            [center_x + bottom_half, bottom_y],
            [center_x - bottom_half, bottom_y],
        ]
    )
    src[:, 0] = np.clip(src[:, 0], 0, width - 1)
    dst[:, 0] = np.clip(dst[:, 0], 0, width - 1)

    matrix = cv2.getPerspectiveTransform(src, dst)
    inverse = cv2.getPerspectiveTransform(dst, src)
    return matrix, inverse, src


def analysis_mask_from_perspective(mask, args):
    height, width = mask.shape[:2]
    if args.perspective == "off":
        return mask, None, None

    matrix, inverse, src = perspective_matrices(width, height, args)
    warped = cv2.warpPerspective(mask, matrix, (width, height), flags=cv2.INTER_NEAREST)
    return warped, inverse, src


def fit_lane_poly(feature):
    points = feature["contour"].reshape(-1, 2).astype(np.float32)
    if len(points) < 6:
        return None

    xs = points[:, 0]
    ys = points[:, 1]
    if np.ptp(ys) < 8:
        return None

    degree = 2 if len(points) >= 18 and np.ptp(ys) >= 35 else 1
    try:
        coeffs = np.polyfit(ys, xs, degree)
    except np.linalg.LinAlgError:
        return None

    if degree == 1:
        coeffs = np.array([0.0, coeffs[0], coeffs[1]], dtype=np.float32)
    return coeffs.astype(np.float32)


def lane_x_at_y(lane, y_value: float) -> float:
    poly = lane.get("poly") if lane else None
    if poly is None:
        return float(lane["center_x"])
    return float(poly[0] * y_value * y_value + poly[1] * y_value + poly[2])


def lane_slope_at_y(lane, y_value: float) -> float:
    poly = lane.get("poly") if lane else None
    if poly is None:
        return 0.0
    return float(2.0 * poly[0] * y_value + poly[1])


def update_lane_width(state: LaneState, measured_width: float | None, default_width: float):
    if measured_width is not None and measured_width > default_width * 0.35:
        if state.lane_width_px is None:
            state.lane_width_px = measured_width
        else:
            state.lane_width_px = 0.88 * state.lane_width_px + 0.12 * measured_width

    if state.lane_width_px is None:
        state.lane_width_px = default_width


def project_point(point, inverse_matrix):
    if inverse_matrix is None:
        return float(point[0]), float(point[1])

    points = np.array([[point]], dtype=np.float32)
    projected = cv2.perspectiveTransform(points, inverse_matrix)[0, 0]
    return float(projected[0]), float(projected[1])


def project_polyline(points, inverse_matrix):
    if len(points) == 0:
        return np.empty((0, 2), dtype=np.int32)
    if inverse_matrix is None:
        return np.round(points).astype(np.int32)

    projected = cv2.perspectiveTransform(points.reshape(-1, 1, 2).astype(np.float32), inverse_matrix)
    return np.round(projected.reshape(-1, 2)).astype(np.int32)


def sample_lane_poly(lane, y_values, width: int):
    if lane is None or lane.get("poly") is None:
        return np.empty((0, 2), dtype=np.float32)

    xs = np.array([lane_x_at_y(lane, y_value) for y_value in y_values], dtype=np.float32)
    xs = np.clip(xs, 0, width - 1)
    return np.column_stack((xs, y_values.astype(np.float32)))


def sample_centerline(left, right, lane_width: float, y_values, width: int):
    if left is not None and right is not None:
        xs = np.array(
            [(lane_x_at_y(left, y_value) + lane_x_at_y(right, y_value)) / 2.0 for y_value in y_values],
            dtype=np.float32,
        )
    elif left is not None:
        xs = np.array([lane_x_at_y(left, y_value) + lane_width / 2.0 for y_value in y_values], dtype=np.float32)
    elif right is not None:
        xs = np.array([lane_x_at_y(right, y_value) - lane_width / 2.0 for y_value in y_values], dtype=np.float32)
    else:
        return np.empty((0, 2), dtype=np.float32)

    xs = np.clip(xs, 0, width - 1)
    return np.column_stack((xs, y_values.astype(np.float32)))


def estimate_curve_bias(left, right, target_y: int) -> float:
    lanes = [lane for lane in (left, right) if lane is not None]
    if not lanes:
        return 0.0

    slopes = [lane_slope_at_y(lane, target_y) for lane in lanes]
    return float(np.clip(np.mean(slopes) / 1.25, -1.0, 1.0))


def smooth_value(previous, current: float, amount: float) -> float:
    if previous is None:
        return current
    amount = float(np.clip(amount, 0.0, 0.98))
    return amount * previous + (1.0 - amount) * current


def compute_command(mask, args, state: LaneState):
    height, width = mask.shape[:2]
    roi_top = int(height * args.roi_start)
    analysis_mask, inverse_matrix, perspective_src = analysis_mask_from_perspective(mask, args)
    original_features = contour_features(mask, roi_top, args.min_area, args.min_height)
    features = contour_features(analysis_mask, roi_top, args.min_area, args.min_height)
    left, right = choose_lanes(features, width, state.last_plan_target_x)

    for lane in (left, right):
        if lane is not None:
            lane["poly"] = fit_lane_poly(lane)

    target_y = int(np.clip(height * args.lookahead_ratio, roi_top, height - 1))
    default_lane_width = width * args.default_lane_width_ratio
    measured_width = None
    if left is not None and right is not None:
        measured_width = abs(lane_x_at_y(right, target_y) - lane_x_at_y(left, target_y))
    update_lane_width(state, measured_width, default_lane_width)
    lane_width = state.lane_width_px or default_lane_width

    if left is not None and right is not None:
        raw_plan_target_x = (lane_x_at_y(left, target_y) + lane_x_at_y(right, target_y)) / 2.0
        state.mode = "two-lane-poly"
        state.missing_frames = 0
    elif left is not None:
        raw_plan_target_x = lane_x_at_y(left, target_y) + lane_width / 2.0
        state.mode = "left-only-poly"
        state.missing_frames = 0
    elif right is not None:
        raw_plan_target_x = lane_x_at_y(right, target_y) - lane_width / 2.0
        state.mode = "right-only-poly"
        state.missing_frames = 0
    else:
        state.missing_frames += 1
        state.mode = "lost-hold"
        raw_plan_target_x = state.last_plan_target_x if state.last_plan_target_x is not None else width / 2.0

    raw_plan_target_x = float(np.clip(raw_plan_target_x, 0, width - 1))
    if state.mode == "lost-hold":
        plan_target_x = state.last_plan_target_x if state.last_plan_target_x is not None else raw_plan_target_x
    else:
        plan_target_x = smooth_value(state.last_plan_target_x, raw_plan_target_x, args.smooth)

    target_x, target_y_original = project_point((plan_target_x, target_y), inverse_matrix)
    target_x = float(np.clip(target_x, 0, width - 1))
    target_y_original = float(np.clip(target_y_original, roi_top, height - 1))

    curve_bias = estimate_curve_bias(left, right, target_y)
    center_error = (target_x - width / 2.0) / (width / 2.0)
    raw_steering = float(np.clip(args.kp * center_error + args.curve_gain * curve_bias, -1.0, 1.0))

    if state.mode == "lost-hold":
        steering = float(np.clip(state.last_steering * args.lost_decay, -1.0, 1.0))
    else:
        steering = smooth_value(state.last_steering, raw_steering, args.steering_smooth)
        steering = float(np.clip(steering, -1.0, 1.0))

    throttle_drop = (
        abs(steering) * args.steer_throttle_drop
        + abs(curve_bias) * args.curve_throttle_drop
        + state.missing_frames * 0.025
    )
    raw_throttle = float(np.clip(args.base_throttle - throttle_drop, args.min_throttle, args.base_throttle))
    throttle = smooth_value(state.last_throttle, raw_throttle, args.throttle_smooth)
    throttle = float(np.clip(throttle, args.min_throttle, args.base_throttle))

    y_values = np.linspace(roi_top, height - 1, 18, dtype=np.float32)
    centerline_plan = sample_centerline(left, right, lane_width, y_values, width)
    left_line = sample_lane_poly(left, y_values, width)
    right_line = sample_lane_poly(right, y_values, width)

    state.last_plan_target_x = plan_target_x
    state.last_target_x = target_x
    state.last_steering = steering
    state.last_throttle = throttle

    return {
        "features": original_features,
        "left": left,
        "right": right,
        "roi_top": roi_top,
        "target_x": target_x,
        "target_y": target_y_original,
        "plan_target_x": plan_target_x,
        "steering": steering,
        "raw_steering": raw_steering,
        "throttle": throttle,
        "raw_throttle": raw_throttle,
        "curve_bias": curve_bias,
        "centerline": project_polyline(centerline_plan, inverse_matrix),
        "left_line": project_polyline(left_line, inverse_matrix),
        "right_line": project_polyline(right_line, inverse_matrix),
        "perspective_src": perspective_src,
    }


def draw_overlay(frame, mask, command, state: LaneState, fps: float, source_name: str):
    height, width = frame.shape[:2]
    roi_top = command["roi_top"]
    target_x = int(command["target_x"])
    target_y = int(command["target_y"])
    center_x = width // 2

    if np.any(mask):
        color_mask = np.zeros_like(frame)
        color_mask[:, :, 1] = mask
        cv2.addWeighted(color_mask, 0.28, frame, 1.0, 0, dst=frame)

    perspective_src = command.get("perspective_src")
    if perspective_src is not None:
        cv2.polylines(frame, [np.round(perspective_src).astype(np.int32)], True, (160, 160, 160), 1)

    cv2.rectangle(frame, (0, roi_top), (width - 1, height - 1), (0, 180, 255), 2)
    cv2.line(frame, (center_x, roi_top), (center_x, height), (255, 0, 0), 2)
    cv2.line(frame, (target_x, roi_top), (target_x, height), (0, 0, 255), 2)
    cv2.circle(frame, (target_x, target_y), 8, (0, 0, 255), -1)

    for feature in command["features"][:6]:
        cv2.drawContours(frame, [feature["contour"]], -1, (0, 255, 0), 2)

    for points, color in (
        (command["left_line"], (255, 255, 0)),
        (command["right_line"], (0, 255, 255)),
        (command["centerline"], (0, 0, 255)),
    ):
        if len(points) < 2:
            continue
        cv2.polylines(frame, [points], False, color, 3, cv2.LINE_AA)

    cv2.rectangle(frame, (10, 10), (1060, 112), (0, 0, 0), -1)
    cv2.putText(
        frame,
        f"LANE FOLLOW | FPS:{fps:.1f} | Source:{source_name} | q:quit",
        (20, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"mode={state.mode} steering={command['steering']:+.2f} throttle={command['throttle']:.2f} lost={state.missing_frames}",
        (20, 72),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"lane_width={state.lane_width_px:.0f}px curve={command['curve_bias']:+.2f} raw={command['raw_steering']:+.2f}",
        (20, 104),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )


def main() -> int:
    args = build_parser().parse_args()
    model_path = Path(args.model).expanduser().resolve()
    if not model_path.exists():
        print(f"Model not found: {model_path}")
        return 1

    device = choose_device(args.device)
    source = parse_camera_source(str(args.source))

    print(f"Loading model: {model_path}")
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
        print("Check cameras with: python3 main.py --list-cameras")
        return 1

    state = LaneState()
    window_name = "YOLO Lane Follow"
    last_time = time.time()
    fps = 0.0

    print("Started lane-follow mode. Press q or ESC to quit.")
    try:
        while True:
            if pending_frame is None:
                ok, frame = cap.read()
                if not ok:
                    print("No frame received from source.")
                    break
            else:
                frame = pending_frame
                pending_frame = None

            inference_frame = apply_preprocess(frame, args.preprocess, args.gamma)
            result = model.predict(
                source=inference_frame,
                conf=args.conf,
                imgsz=args.imgsz,
                device=device,
                verbose=False,
            )[0]

            mask = yolo_masks_to_binary(result, frame.shape, args.min_area)
            command = compute_command(mask, args, state)

            now = time.time()
            dt = now - last_time
            last_time = now
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps else 1.0 / dt

            annotated = frame.copy()
            draw_overlay(annotated, mask, command, state, fps, source_name)

            print(
                f"mode={state.mode} steering={command['steering']:+.3f} "
                f"throttle={command['throttle']:.3f} target_x={command['target_x']:.1f}",
                end="\r",
                flush=True,
            )

            if args.headless:
                continue

            cv2.imshow(window_name, annotated)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    except KeyboardInterrupt:
        print("\nStopped by user.")
    finally:
        cap.release()
        if not args.headless:
            cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
