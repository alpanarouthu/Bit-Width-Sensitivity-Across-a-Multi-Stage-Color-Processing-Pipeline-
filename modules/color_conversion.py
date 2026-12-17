
import numpy as np

from modules.precision import apply_precision


def rgb_to_xyz(image, mode="FP32"):
    """
    Convert gamma-encoded sRGB values to CIE XYZ.

    Supports:
    FP32, FP16, FIXED8, FIXED10, FIXED12, FIXED16.

    Precision is applied at intermediate calculation
    boundaries throughout the conversion.
    """

    # Convert input to selected precision
    rgb = apply_precision(image, mode)

    rgb = np.clip(rgb, 0, 1)

    rgb = apply_precision(rgb, mode)

    # ---------------------------------
    # Step 1: sRGB to linear RGB
    # ---------------------------------

    threshold = apply_precision(
        np.array(0.04045, dtype=np.float32),
        mode
    )

    low_branch = apply_precision(
        rgb / 12.92,
        mode
    )

    shifted = apply_precision(
        rgb + 0.055,
        mode
    )

    shifted = apply_precision(
        shifted / 1.055,
        mode
    )

    power_result = np.power(
        shifted,
        2.4
    )

    high_branch = apply_precision(
        power_result,
        mode
    )

    linear = np.where(
        rgb <= threshold,
        low_branch,
        high_branch
    )

    linear = apply_precision(linear, mode)

    # ---------------------------------
    # Step 2: RGB to XYZ matrix
    # ---------------------------------

    matrix = np.array([
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041]
    ], dtype=np.float32)

    matrix = apply_precision(matrix, mode)

    # ---------------------------------
    # Step 3: Matrix multiplication
    # ---------------------------------

    red = apply_precision(
        linear[:, :, 0:1] * matrix[:, 0],
        mode
    )

    green = apply_precision(
        linear[:, :, 1:2] * matrix[:, 1],
        mode
    )

    blue = apply_precision(
        linear[:, :, 2:3] * matrix[:, 2],
        mode
    )

    first_sum = apply_precision(
        red + green,
        mode
    )

    xyz = apply_precision(
        first_sum + blue,
        mode
    )

    return xyz
