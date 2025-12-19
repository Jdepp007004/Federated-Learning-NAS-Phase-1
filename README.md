# Federated Learning with Neural Architecture Search (FedNAS)

### Solution for Federated Learning while Tackling Obstacles of Heterogeneous Resources

**Phase 1 Implementation: Heterogeneous NAS on CIFAR-10**

---

## 📌 Project Overview

This framework addresses the critical challenge of **resource heterogeneity** in Federated Learning. Traditional FL fails when devices have diverse computational capabilities (e.g., IoT vs. High-end Smartphones).

This project implements a **Supernet-based Neural Architecture Search (NAS)** system that allows each client to train a custom model architecture tailored to its specific hardware constraints (FLOPs/Latency). This ensures participation from low-resource devices while still contributing to a single, high-accuracy global model via **Knowledge Distillation Aggregation**.

---

## 🚀 Key Features Implemented

* 
**Once-For-All Supernet:** A MobileNetV3-style dynamic network capable of elastic depth and width, specifically adapted for CIFAR-10 (32x32 input resolution).


* 
**Resource-Aware Profiling:** Simulates 4 distinct device tiers (**High, Medium, Low, Ultra-low**) with strict FLOPs budgets.


* 
**Automated Subnet Search:** An evolutionary genetic algorithm that extracts the optimal sub-architecture for a specific device in **<2 minutes**.


* 
**Non-IID Data Engine:** Simulates real-world data skew using Dirichlet distribution (), ensuring clients see heterogeneous data distributions.


* 
**Knowledge Distillation Aggregator:** Replaces traditional FedAvg with Ensemble Distillation, allowing the server to merge weights from different architectures without size mismatches.



---

## 📂 Project Structure

```text
fed_nas_project/
├── core/
│   ├── dataset.py       # Handles Non-IID Dirichlet partitioning for CIFAR-10
│   ├── profiler.py      # Estimates FLOPs and enforces Tier constraints
│   ├── search.py        # Genetic Algorithm for NAS subnet selection
│   └── trainer.py       # Contains LocalTrainer and the KDAggregator (Distillation)
├── models/
│   ├── supernet.py      # The elastic Supernet definition (with Stride-1 hack)
│   └── blocks.py        # Dynamic MBConv blocks (MobileNetV3 building blocks)
├── download_data.py     # Script to download CIFAR-10 automatically
├── main_simulation.py   # Quick demo script (5 Rounds) with progress bars
├── run_experiment.py    # Long-running script (20+ Rounds) for collecting results
└── plot_results.py      # Generates accuracy graphs for the report

```

---

## 🛠️ Installation & Setup Order

Follow these steps strictly to get the simulation running.

### 1. Install Dependencies

Ensure you have Python installed, then run the following command to install the required libraries:

```bash
pip install torch torchvision numpy scipy matplotlib tqdm

```

### 2. Download the Dataset

Since the dataset is too large for GitHub, you must run this script to download CIFAR-10 to your local machine:

```bash
python download_data.py

```

> **Note:** Wait for the `[SUCCESS]` message before proceeding.

### 3. Run the Simulation

You can now run the Federated Learning loop using the options below.

---

## 💻 Usage

### Option A: Quick Verification (Demo)

Run a short simulation (**5 rounds**) to verify the pipeline is working. This shows the heterogeneity in action (different clients training different block counts).

```bash
python main_simulation.py

```

### Option B: Full Experiment (Overnight Run)

Run a longer simulation (**20+ rounds**) to generate data for the Phase 1 Report. This saves metrics to `experiment_results.json`.

```bash
python run_experiment.py

```

### Option C: Visualize Results

After running the experiment, generate the graphs for your presentation (Accuracy Curve & Resource Adaptation).

```bash
python plot_results.py

```

**Output:** Saves `phase1_accuracy_graph.png` and `phase1_blocks_graph.png`.

---

## ⚙️ Technical Configuration

### Resource Tiers

The system currently simulates the following FLOPs budgets in `core/profiler.py`:

| Tier Name | Max FLOPs | Target Device Type |
| --- | --- | --- |
| **High** | 40 M | High-end GPU / Smartphone |
| **Medium** | 30 M | Mid-range Device |
| **Low** | 20 M | Budget Phone |
| **Ultra-low** | 12 M | IoT Sensor / Wearable |

### Heterogeneity Settings

* 
**Data Partitioning:**  (High heterogeneity).


* 
**Clients:** 10-20 simulated clients.


* 
**Search Space:** Elastic Depth (layers) and Width (channels).



---

## 👥 Contributors

**Project ID:** 18 

* **T Dheeraj Sai Skand**
* **Sunishka Sarkar**
* **Nikhil Garuda**
* **Praneet Raj V**
