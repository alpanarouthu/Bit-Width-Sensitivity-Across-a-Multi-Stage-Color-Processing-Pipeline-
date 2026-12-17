
# Bit-Width Sensitivity Across a Multi-Stage Color-Processing Pipeline

## Project Description

This project studies how numerical precision affects image quality
in a multi-stage colour-processing pipeline.

## Processing Stages

1. Demosaicing
2. White balancing
3. Gamma correction
4. RGB-to-XYZ conversion

## Precision Modes

- FP32
- FP16
- FIXED16 (Q15-style simulation)

## Technologies

- Python
- NumPy
- SciPy
- Pillow
- Pandas
- Matplotlib
- scikit-image

## Installation

Install the dependencies:

python -m pip install -r requirements.txt

## Dataset

Place JPG or PNG images inside the sample_images folder.

## Execution

Run:

python main.py

## Evaluation

The project evaluates:

- Mean Squared Error (MSE)
- Peak Signal-to-Noise Ratio (PSNR)
- Structural Similarity (SSIM)
- CIEDE2000 colour difference
- Runtime
- Estimated array memory

## Results

The results folder contains:

- Processed output images
- CSV metric tables
- Stage-wise MSE graph
- Runtime comparison graph
- CIEDE2000 graph
- Precision-versus-error graph

## Research Objective

Identify how changing numerical precision at individual
stages affects the final colour-processing output.
