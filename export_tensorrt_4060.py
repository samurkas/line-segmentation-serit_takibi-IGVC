import argparse
from pathlib import Path

import torch
from ultralytics import YOLO


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = PROJECT_DIR / "segment.pt"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export the local YOLO segmentation model to TensorRT on this RTX 4060 PC."
    )
    parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workspace", type=float, default=4.0)
    parser.add_argument(
        "--fp32",
        dest="half",
        action="store_false",
        help="Export FP32 instead of FP16. Default is FP16 for RTX 4060.",
    )
    parser.set_defaults(half=True)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    model_path = Path(args.model).expanduser().resolve()
    if not model_path.exists():
        print(f"Model not found: {model_path}")
        return 1

    if not torch.cuda.is_available():
        print("CUDA is not available to PyTorch, so TensorRT export cannot run yet.")
        print("RTX 4060 is expected here; fix/check the NVIDIA driver first with: nvidia-smi")
        return 1

    print(f"CUDA detected: {torch.cuda.get_device_name(0)}")
    print(f"Exporting {model_path.name} to TensorRT engine...")
    model = YOLO(str(model_path))
    exported_path = model.export(
        format="engine",
        imgsz=args.imgsz,
        device=args.device,
        half=args.half,
        workspace=args.workspace,
    )
    print(f"Exported TensorRT engine: {exported_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
