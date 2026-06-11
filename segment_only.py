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
    last_steering: float = 0.0
    missing_frames: int = 0
    mode: str = "lost"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run YOLO segmentation and follow the lane between segmented stripes."
    )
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
    parser.add_argument("--lost-decay", type=float, default=0.88)
    parser.add_argument("--base-throttle", type=float, default=0.25)
    parser.add_argument("--min-throttle", type=float, default=0.18)
    parser.add_argument(
        "--lane-overlay",
        dest="show_yolo",
        action="store_false",
        help="Start with the lane-follow overlay instead of the black segmentation view.",
    )
    parser.set_defaults(show_yolo=True)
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
        shifted = contour.copy()
        shifted[:, :, 1] += roi_top

        features.append(
            {
                "contour": shifted,
                "area": float(area),
                "box": (x, y + roi_top, w, h),
                "center_x": float(center_x),
                "center_y": float(center_y + roi_top),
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


def update_lane_width(state: LaneState, left, right, default_width: float) -> None:
    if left is not None and right is not None:
        measured = abs(right["center_x"] - left["center_x"])
        if measured > default_width * 0.35:
            if state.lane_width_px is None:
                state.lane_width_px = measured
            else:
                state.lane_width_px = 0.90 * state.lane_width_px + 0.10 * measured

    if state.lane_width_px is None:
        state.lane_width_px = default_width


def curve_bias_from_lanes(left, right) -> float:
    biases = []
    for lane in (left, right):
        if lane is None:
            continue
        sign = np.sign(lane["angle"]) or 1.0
        vertical_deviation = lane["angle"] - sign * 90.0
        biases.append(float(np.clip(vertical_deviation / 45.0, -1.0, 1.0)))
    if not biases:
        return 0.0
    return float(np.mean(biases))


def compute_command(mask, args, state: LaneState):
    height, width = mask.shape[:2]
    roi_top = int(height * args.roi_start)
    features = contour_features(mask, roi_top, args.min_area, args.min_height)
    left, right = choose_lanes(features, width, state.last_target_x)

    default_lane_width = width * args.default_lane_width_ratio
    update_lane_width(state, left, right, default_lane_width)
    lane_width = state.lane_width_px or default_lane_width

    if left is not None and right is not None:
        raw_target_x = (left["center_x"] + right["center_x"]) / 2
        state.mode = "two-lane"
        state.missing_frames = 0
    elif left is not None:
        raw_target_x = left["center_x"] + lane_width / 2
        state.mode = "left-only"
        state.missing_frames = 0
    elif right is not None:
        raw_target_x = right["center_x"] - lane_width / 2
        state.mode = "right-only"
        state.missing_frames = 0
    else:
        raw_target_x = state.last_target_x if state.last_target_x is not None else width / 2
        state.mode = "lost-hold"
        state.missing_frames += 1

    raw_target_x = float(np.clip(raw_target_x, 0, width - 1))
    if state.last_target_x is None:
        target_x = raw_target_x
    elif state.mode == "lost-hold":
        target_x = state.last_target_x
    else:
        target_x = args.smooth * state.last_target_x + (1.0 - args.smooth) * raw_target_x

    center_error = (target_x - width / 2) / (width / 2)
    curve_bias = curve_bias_from_lanes(left, right)
    steering = float(np.clip(args.kp * center_error + args.curve_gain * curve_bias, -1.0, 1.0))

    if state.mode == "lost-hold":
        steering = float(np.clip(state.last_steering * args.lost_decay, -1.0, 1.0))

    throttle_drop = min(abs(steering) * 0.35 + state.missing_frames * 0.025, 0.35)
    throttle = float(np.clip(args.base_throttle - throttle_drop, args.min_throttle, args.base_throttle))

    state.last_target_x = target_x
    state.last_steering = steering

    return {
        "features": features,
        "left": left,
        "right": right,
        "roi_top": roi_top,
        "target_x": target_x,
        "steering": steering,
        "throttle": throttle,
        "curve_bias": curve_bias,
    }


def draw_dark_lane_mask(frame, mask) -> None:
    if not np.any(mask):
        return

    lane_pixels = mask > 0
    dark_layer = frame.copy()
    dark_layer[lane_pixels] = (8, 8, 8)
    cv2.addWeighted(dark_layer, 0.72, frame, 0.28, 0, dst=frame)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(frame, contours, -1, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.drawContours(frame, contours, -1, (80, 80, 80), 1, cv2.LINE_AA)


def draw_yolo_boxes(frame, result) -> None:
    if result.boxes is None:
        return

    names = result.names if hasattr(result, "names") else {}
    boxes = result.boxes
    xyxy = boxes.xyxy.detach().cpu().numpy() if hasattr(boxes.xyxy, "detach") else boxes.xyxy
    cls_values = boxes.cls.detach().cpu().numpy() if boxes.cls is not None and hasattr(boxes.cls, "detach") else boxes.cls
    conf_values = boxes.conf.detach().cpu().numpy() if boxes.conf is not None and hasattr(boxes.conf, "detach") else boxes.conf

    for index, box in enumerate(xyxy):
        x1, y1, x2, y2 = [int(value) for value in box]
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 0), 3)

        class_id = int(cls_values[index]) if cls_values is not None else -1
        label = names.get(class_id, "lane") if isinstance(names, dict) else "lane"
        if conf_values is not None:
            label = f"{label} {float(conf_values[index]):.2f}"

        (text_w, text_h), baseline = cv2.getTextSize(
            label,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            2,
        )
        top = max(0, y1 - text_h - baseline - 8)
        cv2.rectangle(frame, (x1, top), (x1 + text_w + 10, y1), (0, 0, 0), -1)
        cv2.putText(
            frame,
            label,
            (x1 + 5, y1 - baseline - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )


def draw_black_segmentation_view(frame, mask, result, fps: float, source_name: str, args) -> None:
    draw_dark_lane_mask(frame, mask)
    draw_yolo_boxes(frame, result)
    draw_yolo_status(frame, fps, source_name, args)


def draw_lane_overlay(frame, mask, command, state: LaneState, fps: float, source_name: str, args) -> None:
    height, width = frame.shape[:2]
    roi_top = command["roi_top"]
    target_x = int(command["target_x"])
    frame_center_x = width // 2

    draw_dark_lane_mask(frame, mask)

    cv2.rectangle(frame, (0, roi_top), (width - 1, height - 1), (0, 180, 255), 2)
    cv2.line(frame, (frame_center_x, roi_top), (frame_center_x, height), (255, 0, 0), 2)
    cv2.line(frame, (target_x, roi_top), (target_x, height), (0, 0, 255), 2)
    cv2.circle(frame, (target_x, int(height * 0.78)), 8, (0, 0, 255), -1)

    for feature in command["features"][:6]:
        cv2.drawContours(frame, [feature["contour"]], -1, (0, 0, 0), 2, cv2.LINE_AA)

    for lane, color in ((command["left"], (255, 255, 0)), (command["right"], (0, 255, 255))):
        if lane is None:
            continue
        x, y, w, h = lane["box"]
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 1)

    cv2.rectangle(frame, (10, 10), (1040, 112), (0, 0, 0), -1)
    cv2.putText(
        frame,
        f"SEGMENT LANE | FPS:{fps:.1f} | Source:{source_name} | q:quit | y:yolo",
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
        f"conf={args.conf:.2f} lane_width={state.lane_width_px:.0f}px curve={command['curve_bias']:+.2f}",
        (20, 104),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )


def draw_yolo_status(frame, fps: float, source_name: str, args) -> None:
    cv2.rectangle(frame, (10, 10), (760, 82), (0, 0, 0), -1)
    cv2.putText(
        frame,
        f"BLACK SEGMENT | FPS:{fps:.1f} | Source:{source_name} | q:quit | y:lane",
        (20, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"conf={args.conf:.2f} imgsz={args.imgsz} preprocess={args.preprocess}",
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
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
    show_yolo = args.show_yolo
    window_name = "YOLO Segment Lane"
    last_time = time.time()
    fps = 0.0

    print("Started black-segmentation mode. Press q or ESC to quit. Press y to toggle lane overlay.")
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

            if show_yolo:
                annotated = frame.copy()
                draw_black_segmentation_view(annotated, mask, result, fps, source_name, args)
            else:
                annotated = frame.copy()
                draw_lane_overlay(annotated, mask, command, state, fps, source_name, args)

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
            if key == ord("y"):
                show_yolo = not show_yolo
    except KeyboardInterrupt:
        print("\nStopped by user.")
    finally:
        cap.release()
        if not args.headless:
            cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
