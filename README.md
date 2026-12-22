# Intelligent Multi-Class Intrusion Detection in WSN and UAV Networks

## Overview

This repository accompanies the research study entitled:

"Intelligent Multi-Class Intrusion Detection in Wireless Sensor and UAV Networks Using Learning-Based Techniques"

The study presents a comparative evaluation of eight machine learning and deep learning classifiers for multi-class intrusion detection using two network-specific datasets.

## Datasets

- WSN-DS: Wireless Sensor Network intrusion detection dataset.
- UAVIDS-2025: Unmanned Aerial Vehicle network intrusion detection dataset.

## Evaluated Classifiers

1. Random Forest
2. XGBoost
3. Decision Tree
4. Logistic Regression
5. Linear Support Vector Machine
6. Multilayer Perceptron (MLP)
7. One-Dimensional Convolutional Neural Network (CNN1D)
8. Feature-Token Transformer

## Experimental Methodology

The experiments use:

- Stratified training, validation, and test split (70:15:15).
- Five random seeds: 17, 29, 43, 71, and 101.
- Training-based preprocessing and class weighting.
- Accuracy, Precision, Recall, F1-score, and Macro-F1.
- Overlap-aware stratified paired bootstrap with 5,000 replicates.

## Edge-Device Evaluation

The computational evaluation considers two physical platforms:

- Raspberry Pi 5 Model B.
- HP 250 G8 laptop.

The evaluated aspects include inference latency, end-to-end latency, throughput, memory usage, CPU utilization, and networked request-response performance.

Energy measurements are excluded from the reported results because the available measurement records were insufficient for reliable verification.

## Repository Contents

The repository will contain the verified source code, experimental scripts, configuration files, and supplementary materials required to support reproducibility.

## Reproducibility

Detailed instructions for the software environment, dataset preparation, model training, evaluation, and edge-device experiments will be provided with the corresponding scripts.

## License

License information will be specified after the repository contents are finalized.
