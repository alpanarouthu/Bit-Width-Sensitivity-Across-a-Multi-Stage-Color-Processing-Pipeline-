
import numpy as np

from skimage.metrics import structural_similarity
from skimage.color import xyz2lab, deltaE_ciede2000


# Maximum XYZ channel value for normalized D65 sRGB white
XYZ_DATA_RANGE = 1.08883


def calculate_mse(reference, output):

    reference = np.asarray(
        reference,
        dtype=np.float64
    )

    output = np.asarray(
        output,
        dtype=np.float64
    )

    if reference.shape != output.shape:
        raise ValueError("Input images must have the same shape")

    return float(
        np.mean((reference - output) ** 2)
    )


def calculate_psnr(reference, output, data_range):

    mse = calculate_mse(reference, output)

    if mse == 0:
        return float("inf")

    return float(
        10 * np.log10((data_range ** 2) / mse)
    )


def calculate_ssim(reference, output, data_range=XYZ_DATA_RANGE):

    reference = np.asarray(
        reference,
        dtype=np.float32
    )

    output = np.asarray(
        output,
        dtype=np.float32
    )

    if reference.shape != output.shape:
        raise ValueError("Input images must have the same shape")

    if not np.all(np.isfinite(reference)) or not np.all(np.isfinite(output)):
        raise ValueError("Images contain invalid numerical values")

    if reference.ndim != 3 or reference.shape[-1] != 3:
        raise ValueError("Expected an RGB or XYZ image with three channels")

    if min(reference.shape[:2]) < 7:
        raise ValueError("Image dimensions must be at least 7 pixels")

    score = structural_similarity(
        reference,
        output,
        channel_axis=-1,
        data_range=data_range
    )

    # Protect against tiny floating-point deviations
    score = np.clip(score, -1.0, 1.0)

    return float(score)


def calculate_ciede2000(reference_xyz, output_xyz):

    reference_xyz = np.asarray(
        reference_xyz,
        dtype=np.float64
    )

    output_xyz = np.asarray(
        output_xyz,
        dtype=np.float64
    )

    if reference_xyz.shape != output_xyz.shape:
        raise ValueError("XYZ images must have the same shape")

    if not np.all(np.isfinite(reference_xyz)) or not np.all(np.isfinite(output_xyz)):
        raise ValueError("XYZ images contain invalid numerical values")

    # Convert XYZ values to CIELAB using D65
    reference_lab = xyz2lab(
        reference_xyz,
        illuminant="D65"
    )

    output_lab = xyz2lab(
        output_xyz,
        illuminant="D65"
    )

    difference = deltaE_ciede2000(
        reference_lab,
        output_lab
    )

    return float(
        np.mean(difference)
    )
