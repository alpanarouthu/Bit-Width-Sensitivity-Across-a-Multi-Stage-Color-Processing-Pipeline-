
import numpy as np

from modules.precision import apply_precision


def gamma_correction(image, gamma=2.2, mode="FP32"):
    """
    Apply gamma correction using selected precision.

    Precision is applied to:
    1. Input image
    2. Gamma exponent
    3. Power operation output
    4. Final corrected image
    """

    # Convert input to selected precision
    image = apply_precision(
        image,
        mode
    )

    # Keep pixel values within valid range
    image = np.clip(
        image,
        0,
        1
    )

    image = apply_precision(
        image,
        mode
    )

    # Calculate inverse gamma
    inverse_gamma = 1.0 / gamma

    inverse_gamma = apply_precision(
        np.array(inverse_gamma, dtype=np.float32),
        mode
    )

    # Apply gamma correction
    corrected = np.power(
        image,
        float(inverse_gamma)
    )

    corrected = apply_precision(
        corrected,
        mode
    )

    # Keep final image in valid range
    corrected = np.clip(
        corrected,
        0,
        1
    )

    return apply_precision(
        corrected,
        mode
    )
