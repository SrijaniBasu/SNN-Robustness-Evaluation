# Robustness Evaluation of Spiking Neural Networks (SNNs)

**Project:** CS 5300 – Artificial Neural Systems  
**Author:** Srijani Basu  
**Institution:** Western Michigan University  

## 🧠 Project Overview

Spiking Neural Networks (SNNs) are gaining traction for their energy efficiency in neuromorphic hardware and event-based vision tasks. However, their robustness against adversarial manipulation is not well understood.

This project investigates **Neuromorphic Mimicry Attacks (NMA)**—perturbations to spike timing and count—on SNNs trained on the **N-MNIST** dataset. It compares the resilience of two distinct architectures (**Dense vs. Convolutional**) and evaluates the effectiveness of inference-time defense mechanisms.

## 🎯 Project Goals

1.  **Baseline Classification:** Train high-accuracy SNNs on neuromorphic data using `snnTorch`.
2.  **Vulnerability Assessment:** Implement "Mimicry Attacks" (Time Shift, Spike Addition/Deletion).
3.  **Architectural Comparison:** Compare a **Baseline Dense SNN** against an **Extension ConvSNN** to test the hypothesis that spatial features improve robustness.
4.  **Defense Evaluation:** Test lightweight defenses (Spike Jitter, Poisson Noise) to recover accuracy.

---

## 🏗️ Architectures

The project implements two Leaky-Integrate-and-Fire (LIF) models:

1.  **TinySNN (Baseline):**
    * A fully connected (Dense) network.
    * Integrates spatial information globally.
    * *Structure:* Input $\rightarrow$ Flatten $\rightarrow$ Dense $\rightarrow$ LIF $\rightarrow$ Output.

2.  **ConvSNN (Extension):**
    * A Convolutional SNN designed to extract local spatial features.
    * *Structure:* (Conv2d $\rightarrow$ LIF $\rightarrow$ MaxPool) $\times 2$ $\rightarrow$ Dense Output.

---

## ⚔️ Threat Model: Mimicry Attack

The attack perturbs spike trains to maximize misclassification while maintaining biological plausibility:
* **Timing Shift:** Randomly rolling spike tensors along the time axis ($\pm 2$ ms).
* **Spike Deletion:** Randomly dropping 5% of existing spikes ($p=0.05$).
* **Spike Addition:** Injecting random noise spikes into 10% of zero-valued positions ($p=0.10$).

---

## 🛡️ Defense Mechanisms

We evaluated **inference-time** defenses that do not require retraining:
1.  **Spike Jittering:** Randomly shifting spike timing ($\pm 1$ ms) to break attacker dependencies.
2.  **Poisson Noise:** Injecting low-rate random noise ($\lambda=0.02$) to smooth input distributions.

---

## 📊 Experimental Results

Both models were trained for 15 epochs on N-MNIST.

| Metric | Dense SNN (Baseline) | ConvSNN (Extension) |
| :--- | :--- | :--- |
| **Clean Accuracy** | **98.13%** | **98.62%** |
| **Attacked Accuracy** | **13.74%** | **9.87%** |
| **Defended Accuracy** | **13.13%** | **9.87%** |

### Key Findings
1.  **High Sensitivity:** A modification of only ~10% of spike positions resulted in a **>80% drop in accuracy** for both models.
2.  **Architecture Does Not Fix Robustness:** Contrary to the initial hypothesis, the **ConvSNN was less robust** than the simple Dense network under attack, likely due to the sensitivity of local filters to noise injection.
3.  **Defenses Failed:** Simple inference-time filtering (Jitter/Noise) failed to recover accuracy.

---

## 🚀 Getting Started

### Prerequisites
* Python 3.x
* Google Colab (recommended for GPU support) or a local CUDA environment.

### Installation
Install the required neuromorphic libraries:
```bash
pip install snntorch tonic
pip install torch torchvision matplotlib numpy
