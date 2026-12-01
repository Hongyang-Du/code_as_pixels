"""AST-validated pixel-code execution sandbox, region masking, and NPR style primitives."""

from .region import (
    DEFAULT_AREA,
    adaptive_edit_region,
    change_mask,
    downsample_mask_adaptive,
    edit_region,
    gen_size,
    paste_edit_fullres,
    resize_rgb,
)
from .runner import BASE_SAFE_MODULES, EXTENDED_SAFE_MODULES, check_code_safety, run_pixel_code
from .semantic_masks import (
    box_to_rect,
    build_bg_only_mask_and_plate,
    cholesky_color_transfer,
    grabcut_soft_mask,
    soft_ellipse_mask,
)

__all__ = [
    "BASE_SAFE_MODULES",
    "DEFAULT_AREA",
    "EXTENDED_SAFE_MODULES",
    "adaptive_edit_region",
    "box_to_rect",
    "build_bg_only_mask_and_plate",
    "change_mask",
    "check_code_safety",
    "cholesky_color_transfer",
    "downsample_mask_adaptive",
    "edit_region",
    "gen_size",
    "grabcut_soft_mask",
    "paste_edit_fullres",
    "resize_rgb",
    "run_pixel_code",
    "soft_ellipse_mask",
]
