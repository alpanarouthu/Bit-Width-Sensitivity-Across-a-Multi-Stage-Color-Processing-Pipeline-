
import numpy as np
from scipy.ndimage import convolve

from modules.precision import apply_precision


def create_bayer_image(rgb):
    """
    Convert RGB image into an RGGB Bayer mosaic.
    """
    height, width, _ = rgb.shape

    bayer = np.zeros((height, width), dtype=np.float32)

    # RGGB pattern
    bayer[0::2, 0::2] = rgb[0::2, 0::2, 0]
    bayer[0::2, 1::2] = rgb[0::2, 1::2, 1]
    bayer[1::2, 0::2] = rgb[1::2, 0::2, 1]
    bayer[1::2, 1::2] = rgb[1::2, 1::2, 2]

    return bayer


def demosaic_bilinear(bayer, mode="FP32"):
    """
    RGGB bilinear demosaicing with precision simulation.

    Interpolation uses separate kernels for red, green and blue.
    Accumulation is performed in float32, and precision is
    simulated at the output of each interpolation stage.
    """

    bayer = np.asarray(bayer, dtype=np.float32)
    bayer = apply_precision(bayer, mode)

    height, width = bayer.shape

    # RGGB colour masks
    red_mask = np.zeros((height, width), dtype=np.float32)
    green_mask = np.zeros((height, width), dtype=np.float32)
    blue_mask = np.zeros((height, width), dtype=np.float32)

    red_mask[0::2, 0::2] = 1.0

    green_mask[0::2, 1::2] = 1.0
    green_mask[1::2, 0::2] = 1.0

    blue_mask[1::2, 1::2] = 1.0

    # Bilinear interpolation kernels
    green_kernel = np.array([
        [0, 1, 0],
        [1, 4, 1],
        [0, 1, 0]
    ], dtype=np.float32) / 4.0

    red_blue_kernel = np.array([
        [1, 2, 1],
        [2, 4, 2],
        [1, 2, 1]
    ], dtype=np.float32) / 4.0

    def interpolate(mask, kernel):

        # Keep masks and kernels in float32 so small
        # interpolation weights do not become zero.
        measured = bayer * mask

        numerator = convolve(
            measured,
            kernel,
            mode="mirror"
        )

        denominator = convolve(
            mask,
            kernel,
            mode="mirror"
        )

        result = np.divide(
            numerator,
            denominator,
            out=np.zeros_like(numerator),
            where=denominator > 1e-8
        )

        return apply_precision(result, mode)

    # Green is interpolated with its cross-shaped kernel.
    green = interpolate(green_mask, green_kernel)

    # Red and blue use the wider bilinear kernel.
    red = interpolate(red_mask, red_blue_kernel)
    blue = interpolate(blue_mask, red_blue_kernel)

    # Preserve the original measured Bayer samples.
    red[0::2, 0::2] = bayer[0::2, 0::2]
    green[0::2, 1::2] = bayer[0::2, 1::2]
    green[1::2, 0::2] = bayer[1::2, 0::2]
    blue[1::2, 1::2] = bayer[1::2, 1::2]

    rgb = np.stack([red, green, blue], axis=-1)

    return apply_precision(rgb, mode)
