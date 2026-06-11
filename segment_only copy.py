import argparse
import time
from pathlib import Path

import cv2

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
)
from ultralytics import YOLO


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run only the YOLO segmentation model.")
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
    parser.add_argument("--headless", action="store_true")
    return parser


def draw_status(frame, fps: float, source_name: str, args) -> None:
    cv2.rectangle(frame, (10, 10), (760, 82), (0, 0, 0), -1)
    cv2.putText(
        frame,
        f"SEGMENT ONLY | FPS: {fps:.1f} | Source: {source_name} | q: quit",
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

    window_name = "YOLO Segment Only"
    last_time = time.time()
    fps = 0.0

    print("Started segment-only mode. Press q or ESC to quit.")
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
            annotated = result.plot()

            now = time.time()
            dt = now - last_time
            last_time = now
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps else 1.0 / dt

            draw_status(annotated, fps, source_name, args)

            if args.headless:
                continue

            cv2.imshow(window_name, annotated)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    except KeyboardInterrupt:
        print("Stopped by user.")
    finally:
        cap.release()
        if not args.headless:
            cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
