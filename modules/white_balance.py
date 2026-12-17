
import numpy as np

from modules.precision import apply_precision


def white_balance(image, mode="FP32"):
    """
    Apply Gray-World White Balancing.

    Channel means are calculated using FP32 accumulation
    to avoid overflow for large images.

    Precision is applied to intermediate values,
    gains and pixel multiplication.
    """

    image = apply_precision(image, mode)

    # Step 1: Calculate channel means.
    # Use FP32 accumulation instead of summing all pixels
    # and then quantizing a very large sum.

    channel_means = np.mean(
        image,
        axis=(0, 1),
        dtype=np.float32
    )

    channel_means = apply_precision(
        channel_means,
        mode
    )

    # Step 2: Calculate the gray average.

    gray_sum = np.sum(
        channel_means,
        dtype=np.float32
    )

    gray_value = gray_sum / 3.0

    gray_value = apply_precision(
        np.array(gray_value, dtype=np.float32),
        mode
    )

    # Step 3: Avoid division by zero.

    safe_means = np.maximum(
        channel_means,
        1e-4
    )

    safe_means = apply_precision(
        safe_means,
        mode
    )

    # Step 4: Calculate white balance gains.

    gains = gray_value / safe_means

    # Limit gains to the representable range
    # of the current fixed-point simulation.
    gains = np.clip(gains, 0.0, 1.99)

    gains = apply_precision(
        gains,
        mode
    )

    gains = gains.reshape(1, 1, 3)

    # Step 5: Apply gains to image pixels.

    balanced = image * gains

    balanced = apply_precision(
        balanced,
        mode
    )

    # Step 6: Keep RGB values in the range 0 to 1.

    balanced = np.clip(
        balanced,
        0.0,
        1.0
    )

    balanced = apply_precision(
        balanced,
        mode
    )

    return balanced
