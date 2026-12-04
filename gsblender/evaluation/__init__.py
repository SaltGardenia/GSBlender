"""Evaluation & diagnostics (EV-01 ... EV-22)."""

from gsblender.evaluation.diagnostics import (
    Evaluator,
    calculate_image_error,
    calculate_lpips,
    calculate_psnr,
    calculate_ssim,
    detect_render_artifacts,
)

__all__ = [
    "Evaluator", "calculate_image_error", "calculate_lpips", "calculate_psnr",
    "calculate_ssim", "detect_render_artifacts",
]
