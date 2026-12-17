
import numpy as np


def apply_precision(image, mode):
    """
    Simulate numerical precision formats.

    FP32      : 32-bit floating point
    FP16      : 16-bit floating point
    FIXED8    : 8-bit signed fixed point
    FIXED10   : 10-bit signed fixed point
    FIXED12   : 12-bit signed fixed point
    FIXED16   : 16-bit signed fixed point

    Fixed-point formats use a signed range
    approximately from -2 to +2.
    """

    image = np.asarray(image, dtype=np.float32)

    if mode == "FP32":

        return image.astype(np.float32)

    elif mode == "FP16":

        return image.astype(np.float16).astype(np.float32)

    elif mode.startswith("FIXED"):

        total_bits = int(mode.replace("FIXED", ""))

        if total_bits not in [8, 10, 12, 16]:
            raise ValueError("Unsupported fixed-point format")

        # One sign bit and one integer magnitude bit
        fractional_bits = total_bits - 2

        scale = 2 ** fractional_bits

        minimum = -(2 ** (total_bits - 1))

        maximum = (2 ** (total_bits - 1)) - 1

        quantized = np.round(image * scale)

        quantized = np.clip(
            quantized,
            minimum,
            maximum
        )

        result = quantized / scale

        return result.astype(np.float32)

    else:

        raise ValueError("Unknown precision mode: " + mode)


PRECISION_MODES = [
    "FP32",
    "FP16",
    "FIXED8",
    "FIXED10",
    "FIXED12",
    "FIXED16"
]
