from __future__ import annotations

import argparse
from pathlib import Path

from .config import ClusterConfig, QualityConfig, RunConfig
from .pipeline import run_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Detect possible face enrollment identity fraud.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run = subparsers.add_parser("run", help="Run the full enrollment fraud pipeline.")
    run.add_argument("--input", required=True, type=Path, help="Zip archive or extracted dataset directory.")
    run.add_argument("--output", required=True, type=Path, help="Directory for reports.")
    run.add_argument("--max-images", type=int, default=None, help="Optional global image cap.")
    run.add_argument("--max-images-per-identity", type=int, default=None, help="Optional per-identity cap.")
    run.add_argument("--provider", default="CPUExecutionProvider", help="ONNX Runtime provider.")
    run.add_argument("--det-size", type=int, nargs=2, default=(640, 640), metavar=("W", "H"))

    run.add_argument("--min-face-score", type=float, default=0.60)
    run.add_argument("--min-face-size", type=int, default=64)
    run.add_argument("--min-blur-score", type=float, default=35.0)
    run.add_argument("--min-brightness", type=float, default=35.0)
    run.add_argument("--max-brightness", type=float, default=225.0)

    run.add_argument("--min-cluster-size", type=int, default=4)
    run.add_argument("--min-samples", type=int, default=None)
    run.add_argument("--cluster-selection-epsilon", type=float, default=0.0)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "run":
        config = RunConfig(
            input_path=args.input,
            output_dir=args.output,
            max_images=args.max_images,
            max_images_per_identity=args.max_images_per_identity,
            provider=args.provider,
            det_size=tuple(args.det_size),
            quality=QualityConfig(
                min_face_score=args.min_face_score,
                min_face_size=args.min_face_size,
                min_blur_score=args.min_blur_score,
                min_brightness=args.min_brightness,
                max_brightness=args.max_brightness,
            ),
            clustering=ClusterConfig(
                min_cluster_size=args.min_cluster_size,
                min_samples=args.min_samples,
                cluster_selection_epsilon=args.cluster_selection_epsilon,
            ),
        )
        summary = run_pipeline(config)
        print("Pipeline complete")
        for key, value in summary.items():
            print(f"{key}: {value}")


if __name__ == "__main__":
    main()
