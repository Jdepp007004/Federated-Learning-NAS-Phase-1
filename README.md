Federated Learning with Neural Architecture Search (FedNAS)
Solution for Federated Learning while Tackling Obstacles of Heterogeneous Resources

Phase 1 Implementation: Heterogeneous NAS on CIFAR-10

📌 Project Overview
This framework addresses the critical challenge of resource heterogeneity in Federated Learning.
Traditional FL fails when devices have diverse computational capabilities (IoT vs. High-end Smartphones).

This project implements a Supernet-based Neural Architecture Search (NAS) system that allows each client to train a custom model architecture tailored to its specific hardware constraints (FLOPs/Latency), while still contributing to a single, high-accuracy global model via Knowledge Distillation Aggregation.

🚀 Key Features Implemented

Once-For-All Supernet: A MobileNetV3-style dynamic network capable of elastic depth and width, adapted for CIFAR-10 (32x32 input resolution).
Resource-Aware Profiling: Simulates 4 distinct device tiers (High, Medium, Low, Ultra-low) with strict FLOPs budgets.
Automated Subnet Search: An evolutionary genetic algorithm that extracts the optimal sub-architecture for a specific device in <2 minutes.
Non-IID Data Engine: Simulates real-world data skew using Dirichlet distribution (alpha=0.1), ensuring clients see heterogeneous data distributions.
Knowledge Distillation Aggregator: Replaces traditional FedAvg with Ensemble Distillation, allowing the server to merge weights from different architectures without size mismatches.

📂 Project Structure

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

🛠️ Installation & Setup OrderFollow these steps strictly to get the simulation running.
Install DependenciesEnsure you have Python installed, then run:
pip install torch torchvision numpy scipy matplotlib tqdm
Download the DatasetSince the dataset is too large for GitHub, you must run this script to download CIFAR-10 to your local machine:
python download_data.py
Wait for the [SUCCESS] message before proceeding.
Run the SimulationYou can now run the Federated Learning loop.
💻 UsageOption 
A: Quick Verification (Demo)
Run a short simulation (5 rounds) to verify the pipeline is working. This shows the heterogeneity in action (different clients training different block counts).
python main_simulation.py
Option B: Full Experiment (Overnight Run)
Run a longer simulation (20+ rounds) to generate data for the Phase 1 Report. This saves metrics to experiment_results.json.
python run_experiment.py
Option C: Visualize ResultsAfter running the experiment, generate the graphs for your presentation (Accuracy Curve & Resource Adaptation).
python plot_results.py
Output: Saves phase1_accuracy_graph.png and phase1_blocks_graph.png.
⚙️ Technical Configuration
Resource Tiers
The system currently simulates the following FLOPs budgets in core/profiler.py:
Tier Name,   Max FLOPs,   Target Device Type
High,        40 M,        High-end GPU/Smartphone
Medium,      30 M,        Mid-range Device
Low,         20 M,        Budget Phone
Ultra-low,   12 M,        IoT Sensor / Wearable
Heterogeneity Settings :
Data Partitioning: alpha=0.1 (High heterogeneity)
Clients: 10-20 simulated clients
Search Space: Elastic Depth (layers) and Width (channels)
👥 Contributors
Project ID: 18
T Dheeraj Sai Skand
Sunishka Sarkar
Nikhil Garuda
Praneet Raj V