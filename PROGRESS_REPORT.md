# Spintronics AI Accelerator Simulator - Progress Report

This document tracks the development milestones of the Binarized Neural Network (BNN) to MTJ hardware-aware inference simulator.

## Milestone 0: Foundational Research & Spintronics Theory

**Status:** Completed

* Completed a comprehensive theoretical study of the Spintronics course materials provided by Dr. Amir Capua.


* Researched the fundamental physics of magnetic memory devices, including spin dynamics, exchange interaction, magnetic domains, and single-domain particle behavior.


* Analyzed the core technologies of the Spintronics Lab, focusing specifically on Magnetic Tunnel Junctions (MTJ) and STT-MRAM for In-Memory Computing and neuromorphic AI applications.



## Milestone 1: BNN Training & Weights Extraction (Software Phase)

**Status:** Completed

* Trained a Binarized Neural Network (BNN) in PyTorch for image classification (MNIST dataset).
* Extracted discrete binary weights (+1 / -1) to simulate the parallel and anti-parallel resistance states of MTJ devices.
* Generated "Golden Test Vectors" (test inputs, expected logits, and true labels) to serve as a baseline for verifying the C++ hardware simulator's accuracy.

## Milestone 2: C++ Simulator Core & Ideal Inference

**Status:** Completed

* **Virtual Crossbar Infrastructure:** Developed the `VirtualCrossbar` C++ class, creating an efficient 2D array data structure to simulate the memory device layout.
* **Data Mapping:** Implemented file-parsing mechanisms to load and map the extracted binary CSV weights directly into the virtual MTJ crossbar matrix.
* **Ideal Forward Pass:** Implemented matrix-vector multiplication (dot product) and sign activation functions for multi-layer inference.
* **Verification:** Built a regression testing suite (`main.cpp`) that processes the 100 golden test vectors through the C++ simulator. The simulator achieved a 100% computational match with the golden reference model and successfully classified 96/100 images under ideal, noise-free conditions.
* **Full Test-Set Verification:** Exported all 10,000 MNIST test images with `export_full_test.py`. The C++ simulator matched the golden reference on 10,000 of 10,000 images, with 94.30% accuracy in both Python and C++.

## Milestone 3: Analog MTJ Model, Noise Injection & Sweeps

**Status:** In progress

* **MTJ device model:** each weight is stored in a P/AP differential pair on two bit lines; inputs drive the word lines with +/-V_read and each bit line sums the cell currents. The model predicts the same class as the integer model on all 10,000 test images (device values are placeholders until lab data is available).
* **Noise Injector:** lognormal resistance variation and bit flips (per device or per weight), seeded and unit-tested.
* **Noise sweeps (`sweep.py`):** runs the simulator over a grid of noise levels with 30 seeds per point and reports the mean accuracy, the 95% confidence interval, the drop from the noise-free accuracy and the largest noise level within a 1, 2 or 5 percentage-point drop, with plots.
* **Full test-set sweep results:** the sweeps were run on the full 10,000-image test set with 30 seeds per point (bit flips per device). Noise-free accuracy is 94.30%. Resistance variation keeps the mean drop below 2 points up to sigma = 0.2 (1.74 points). The bit-error rate keeps the mean drop below 1 point up to p = 0.05 (0.9993 points, just below the limit), and the drop is 2.59 points at p = 0.1. Figures: `report_figures/fig3_accuracy_vs_resistance_variation.png` and `report_figures/fig4_accuracy_vs_bit_error_rate.png`; full tables in the README (Section 5, Results).

## Next Steps

* Add read noise (drawn at every read) and replace the placeholder device values with lab data.
* Add a resistance-summation array model (series MTJ columns, as in Jung et al., Nature 2022) and compare it with the current-summation model.
