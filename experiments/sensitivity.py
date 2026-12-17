
import numpy as np

from modules.precision import PRECISION_MODES

from modules.demosaicing import (
    create_bayer_image,
    demosaic_bilinear
)

from modules.white_balance import white_balance
from modules.gamma import gamma_correction
from modules.color_conversion import rgb_to_xyz


# Four stages of the colour-processing pipeline
STAGES = [
    "demosaicing",
    "white_balance",
    "gamma",
    "color_conversion"
]


# All reduced precision formats
REDUCED_MODES = [
    mode for mode in PRECISION_MODES
    if mode != "FP32"
]


def run_pipeline(image, precision_settings, return_stages=False):
    """
    Run the complete colour-processing pipeline.

    Each stage receives its selected precision.

    return_stages=True returns the intermediate
    output of every processing stage.
    """

    stage_outputs = {}

    # ---------------------------------
    # Stage 1: Demosaicing
    # ---------------------------------

    bayer = create_bayer_image(image)

    rgb = demosaic_bilinear(
        bayer,
        precision_settings["demosaicing"]
    )

    stage_outputs["demosaicing"] = np.copy(rgb)

    # ---------------------------------
    # Stage 2: White Balance
    # ---------------------------------

    rgb = white_balance(
        rgb,
        precision_settings["white_balance"]
    )

    stage_outputs["white_balance"] = np.copy(rgb)

    # ---------------------------------
    # Stage 3: Gamma Correction
    # ---------------------------------

    rgb = gamma_correction(
        rgb,
        mode=precision_settings["gamma"]
    )

    stage_outputs["gamma"] = np.copy(rgb)

    # ---------------------------------
    # Stage 4: RGB to XYZ Conversion
    # ---------------------------------

    xyz = rgb_to_xyz(
        rgb,
        precision_settings["color_conversion"]
    )

    stage_outputs["color_conversion"] = np.copy(xyz)

    if return_stages:

        return xyz, stage_outputs

    return xyz


def get_experiments():
    """
    Generate all precision experiments.

    Experiment groups:

    1. FP32 reference
    2. Independent stage precision experiments
    3. Combined reduced precision experiments
    """

    experiments = []

    # ---------------------------------
    # Experiment 1: FP32 reference
    # ---------------------------------

    reference = {
        stage: "FP32"
        for stage in STAGES
    }

    experiments.append(
        ("FP32_REFERENCE", reference)
    )

    # ---------------------------------
    # Experiment 2: Change one stage
    # at a time
    # ---------------------------------

    for stage in STAGES:

        for mode in REDUCED_MODES:

            settings = reference.copy()

            settings[stage] = mode

            experiment_name = stage + "_" + mode

            experiments.append(
                (experiment_name, settings)
            )

    # ---------------------------------
    # Experiment 3: Change all stages
    # together
    # ---------------------------------

    for mode in REDUCED_MODES:

        settings = {
            stage: mode
            for stage in STAGES
        }

        experiment_name = "ALL_" + mode

        experiments.append(
            (experiment_name, settings)
        )

    return experiments
