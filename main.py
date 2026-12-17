
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

IMAGE_FOLDER = BASE_DIR / "sample_images"
RESULT_FOLDER = BASE_DIR / "results"

RESULT_FOLDER.mkdir(parents=True, exist_ok=True)

SELECTED_IMAGES = [
    "colourful.jpg",
    "portrait.jpg"
]

STAGES = [
    "demosaicing",
    "white_balance",
    "gamma",
    "color_conversion"
]

PRECISION_ORDER = [
    "FP16",
    "FIXED8",
    "FIXED10",
    "FIXED12",
    "FIXED16"
]

FIXED_BITS = [8, 10, 12, 16]


# ============================================================
# 2. LOAD IMAGES
# ============================================================

def load_images():

    images = {}

    if not IMAGE_FOLDER.exists():
        raise FileNotFoundError(
            f"Image folder not found: {IMAGE_FOLDER}"
        )

    available_files = {
        p.name.lower(): p
        for p in IMAGE_FOLDER.iterdir()
        if p.is_file()
    }

    for filename in SELECTED_IMAGES:

        image_path = available_files.get(filename.lower())

        if image_path is None:
            print("Image not found:", filename)
            continue

        image = Image.open(image_path).convert("RGB")

        image = np.asarray(
            image,
            dtype=np.float32
        ) / 255.0

        if not np.all(np.isfinite(image)):
            raise ValueError(
                f"Invalid pixel values in {filename}"
            )

        images[image_path.name] = image

        print(
            f"Loaded: {image_path.name} | "
            f"Shape: {image.shape}"
        )

    if not images:
        raise FileNotFoundError(
            "No selected images found in sample_images."
        )

    return images


# ============================================================
# 3. SAVE OUTPUT IMAGE
# ============================================================

def save_rgb_image(image, output_path):

    image = np.asarray(image, dtype=np.float32)

    image = np.nan_to_num(
        image,
        nan=0.0,
        posinf=1.0,
        neginf=0.0
    )

    image = np.clip(image, 0.0, 1.0)

    image = (
        image * 255
    ).round().astype(np.uint8)

    Image.fromarray(image).save(output_path)


# ============================================================
# 4. GRAPH 1: CIEDE2000 COMPARISON
# ============================================================

def plot_ciede2000(summary_df):

    df = summary_df[
        summary_df["Experiment"] != "FP32_REFERENCE"
    ].copy()

    experiments = list(df["Experiment"].drop_duplicates())

    x = np.arange(len(experiments))
    width = 0.35

    fig, ax = plt.subplots(figsize=(18, 8))

    image_names = list(df["Image"].drop_duplicates())

    for i, image_name in enumerate(image_names):

        image_df = (
            df[df["Image"] == image_name]
            .set_index("Experiment")
            .reindex(experiments)
        )

        positions = x + (i - (len(image_names) - 1) / 2) * width

        ax.bar(
            positions,
            image_df["CIEDE2000"].values,
            width=width,
            label=image_name
        )

    ax.set_title(
        "CIEDE2000 Comparison Across Experiments",
        fontsize=15
    )

    ax.set_xlabel("Experiment")
    ax.set_ylabel("Mean CIEDE2000 Error")

    ax.set_xticks(x)
    ax.set_xticklabels(
        experiments,
        rotation=75,
        ha="right",
        fontsize=8
    )

    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        RESULT_FOLDER / "ciede2000_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# ============================================================
# 5. GRAPH 2: PRECISION VS ERROR
# ============================================================

def plot_precision_vs_error(summary_df):

    stages = STAGES

    image_names = list(summary_df["Image"].drop_duplicates())

    fig, axes = plt.subplots(
        2, 2,
        figsize=(15, 11)
    )

    axes = axes.flatten()

    for ax_index, ax in enumerate(axes):

        if ax_index >= len(image_names):
            ax.axis("off")
            continue

        image_name = image_names[ax_index]

        image_df = summary_df[
            summary_df["Image"] == image_name
        ]

        for stage in stages:

            errors = []

            for precision in PRECISION_ORDER:

                experiment = f"{stage}_{precision}"

                row = image_df[
                    image_df["Experiment"] == experiment
                ]

                if row.empty:
                    errors.append(np.nan)
                else:
                    errors.append(
                        float(row.iloc[0]["MSE"])
                    )

            ax.plot(
                FIXED_BITS,
                errors[1:],
                marker="o",
                linewidth=2,
                markersize=6,
                label=stage.replace("_", " ").title()
            )

        ax.set_title(image_name)

        ax.set_xlabel("Fixed-point Bit Width")
        ax.set_ylabel("Final Pipeline MSE")

        ax.set_xticks(FIXED_BITS)
        ax.set_yscale("log")

        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle(
        "Precision vs Error Across Processing Stages",
        fontsize=16
    )

    plt.tight_layout()

    plt.savefig(
        RESULT_FOLDER / "precision_vs_error.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# ============================================================
# 6. GRAPH 3: RUNTIME COMPARISON
# ============================================================

def plot_runtime(summary_df):

    df = summary_df[
        summary_df["Experiment"] != "FP32_REFERENCE"
    ].copy()

    experiments = list(df["Experiment"].drop_duplicates())

    x = np.arange(len(experiments))
    width = 0.35

    fig, ax = plt.subplots(figsize=(18, 8))

    image_names = list(df["Image"].drop_duplicates())

    for i, image_name in enumerate(image_names):

        image_df = (
            df[df["Image"] == image_name]
            .set_index("Experiment")
            .reindex(experiments)
        )

        positions = x + (i - (len(image_names) - 1) / 2) * width

        ax.bar(
            positions,
            image_df["Runtime_Seconds"].values,
            width=width,
            label=image_name
        )

    ax.set_title(
        "Runtime Comparison Across Experiments",
        fontsize=15
    )

    ax.set_xlabel("Experiment")
    ax.set_ylabel("Runtime (Seconds)")

    ax.set_xticks(x)
    ax.set_xticklabels(
        experiments,
        rotation=75,
        ha="right",
        fontsize=8
    )

    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        RESULT_FOLDER / "runtime_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# ============================================================
# 7. GRAPH 4: STAGE-WISE MSE
# ============================================================

def plot_stagewise_mse(stage_df):

    stages = STAGES

    image_names = list(stage_df["Image"].drop_duplicates())

    fig, axes = plt.subplots(
        2, 2,
        figsize=(15, 11)
    )

    axes = axes.flatten()

    for ax_index, ax in enumerate(axes):

        if ax_index >= len(image_names):
            ax.axis("off")
            continue

        image_name = image_names[ax_index]

        image_df = stage_df[
            stage_df["Image"] == image_name
        ]

        for stage in stages:

            stage_data = image_df[
                image_df["Stage"] == stage
            ]

            values = []

            for precision in PRECISION_ORDER:

                row = stage_data[
                    stage_data["Precision"] == precision
                ]

                if row.empty:
                    values.append(np.nan)
                else:
                    values.append(
                        float(row.iloc[0]["MSE"])
                    )

            ax.plot(
                range(len(PRECISION_ORDER)),
                values,
                marker="o",
                linewidth=2,
                markersize=6,
                label=stage.replace("_", " ").title()
            )

        ax.set_title(image_name)

        ax.set_xlabel("Precision Format")
        ax.set_ylabel("Stage-wise MSE")

        ax.set_xticks(
            range(len(PRECISION_ORDER))
        )

        ax.set_xticklabels(PRECISION_ORDER)

        ax.set_yscale("log")

        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle(
        "Stage-wise MSE Across Precision Formats",
        fontsize=16
    )

    plt.tight_layout()

    plt.savefig(
        RESULT_FOLDER / "stagewise_mse.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# ============================================================
# 8. GENERATE ALL FOUR GRAPHS
# ============================================================

def make_graphs(summary_df, stage_df):

    print("\nGenerating graphs...")

    plot_ciede2000(summary_df)

    plot_precision_vs_error(summary_df)

    plot_runtime(summary_df)

    plot_stagewise_mse(stage_df)

    print("All four graphs generated successfully.")


# ============================================================
# 9. REGENERATE GRAPHS FROM EXISTING CSV FILES
# ============================================================

def regenerate_graphs():

    summary_path = RESULT_FOLDER / "summary_metrics.csv"
    stage_path = RESULT_FOLDER / "stage_metrics.csv"

    if not summary_path.exists():
        raise FileNotFoundError(
            "summary_metrics.csv not found."
        )

    if not stage_path.exists():
        raise FileNotFoundError(
            "stage_metrics.csv not found."
        )

    summary_df = pd.read_csv(summary_path)
    stage_df = pd.read_csv(stage_path)

    required_summary = [
        "Image",
        "Experiment",
        "MSE",
        "CIEDE2000",
        "Runtime_Seconds"
    ]

    required_stage = [
        "Image",
        "Stage",
        "Precision",
        "MSE"
    ]

    for column in required_summary:
        if column not in summary_df.columns:
            raise ValueError(
                f"Missing summary column: {column}"
            )

    for column in required_stage:
        if column not in stage_df.columns:
            raise ValueError(
                f"Missing stage column: {column}"
            )

    if summary_df.empty or stage_df.empty:
        raise ValueError("CSV files contain no experiment records.")

    make_graphs(summary_df, stage_df)

    print("\nGraphs regenerated successfully.")
    print("Results folder:", RESULT_FOLDER.resolve())


# ============================================================
# 10. CALCULATE FINAL METRICS
# ============================================================

def calculate_final_metrics(reference, output):

    from experiments.metrics import (
        calculate_mse,
        calculate_psnr,
        calculate_ssim,
        calculate_ciede2000
    )

    data_range = 1.08883

    return {
        "MSE": calculate_mse(reference, output),

        "PSNR": calculate_psnr(
            reference,
            output,
            data_range=data_range
        ),

        "SSIM": calculate_ssim(
            reference,
            output,
            data_range=data_range
        ),

        "CIEDE2000": calculate_ciede2000(
            reference,
            output
        )
    }


# ============================================================
# 11. RUN EXPERIMENTS
# ============================================================

def main():

    from experiments.sensitivity import (
        STAGES as PIPELINE_STAGES,
        get_experiments,
        run_pipeline
    )

    from skimage.color import xyz2rgb

    from experiments.metrics import (
        calculate_mse,
        calculate_psnr,
        calculate_ssim
    )

    images = load_images()

    summary_results = []
    stage_results = []

    experiments = get_experiments()

    print("\n===================================")
    print("EXPERIMENT CONFIGURATION")
    print("===================================")

    print("Images:", len(images))
    print("Experiments per image:", len(experiments))

    print(
        "Expected total experiments:",
        len(images) * len(experiments)
    )

    for image_name, image in images.items():

        print("\n===================================")
        print("Processing:", image_name)
        print("===================================")

        reference_settings = {
            stage: "FP32"
            for stage in PIPELINE_STAGES
        }

        reference_output, reference_stages = run_pipeline(
            image,
            reference_settings,
            return_stages=True
        )

        if not np.all(np.isfinite(reference_output)):
            raise ValueError(
                f"FP32 reference contains NaN or Inf: {image_name}"
            )

        for experiment_name, settings in experiments:

            print("Running:", experiment_name)

            start_time = time.perf_counter()

            output, stage_outputs = run_pipeline(
                image,
                settings,
                return_stages=True
            )

            runtime = time.perf_counter() - start_time

            if not np.all(np.isfinite(output)):
                raise ValueError(
                    f"Invalid output: {experiment_name}, {image_name}"
                )

            final_metrics = calculate_final_metrics(
                reference_output,
                output
            )

            summary_results.append({

                "Image": image_name,
                "Experiment": experiment_name,

                "Demosaicing": settings["demosaicing"],
                "White_Balance": settings["white_balance"],
                "Gamma": settings["gamma"],
                "Color_Conversion": settings["color_conversion"],

                "MSE": final_metrics["MSE"],
                "PSNR": final_metrics["PSNR"],
                "SSIM": final_metrics["SSIM"],
                "CIEDE2000": final_metrics["CIEDE2000"],

                "Runtime_Seconds": runtime,
                "Output_Array_Memory_Bytes": output.nbytes
            })

            for stage in PIPELINE_STAGES:

                stage_reference = reference_stages[stage]
                stage_output = stage_outputs[stage]

                stage_range = (
                    1.08883
                    if stage == "color_conversion"
                    else 1.0
                )

                stage_results.append({

                    "Image": image_name,
                    "Experiment": experiment_name,
                    "Stage": stage,
                    "Precision": settings[stage],

                    "MSE": calculate_mse(
                        stage_reference,
                        stage_output
                    ),

                    "PSNR": calculate_psnr(
                        stage_reference,
                        stage_output,
                        data_range=stage_range
                    ),

                    "SSIM": calculate_ssim(
                        stage_reference,
                        stage_output,
                        data_range=stage_range
                    )
                })

            rgb_output = xyz2rgb(
                np.clip(output, 0.0, None)
            )

            output_filename = (
                f"{Path(image_name).stem}_{experiment_name}.png"
            )

            save_rgb_image(
                rgb_output,
                RESULT_FOLDER / output_filename
            )

    summary_df = pd.DataFrame(summary_results)
    stage_df = pd.DataFrame(stage_results)

    summary_df.to_csv(
        RESULT_FOLDER / "summary_metrics.csv",
        index=False
    )

    stage_df.to_csv(
        RESULT_FOLDER / "stage_metrics.csv",
        index=False
    )

    make_graphs(summary_df, stage_df)

    print("\n===================================")
    print("EXPERIMENTS COMPLETED")
    print("===================================")

    print("Images processed:", len(images))
    print("Experiments per image:", len(experiments))
    print("Total experiments:", len(summary_df))
    print("Stage-wise records:", len(stage_df))

    print("Results folder:", RESULT_FOLDER.resolve())


# ============================================================
# 12. PROGRAM ENTRY
# ============================================================

if __name__ == "__main__":

    if "--graphs-only" in sys.argv:

        regenerate_graphs()

    else:

        main()
