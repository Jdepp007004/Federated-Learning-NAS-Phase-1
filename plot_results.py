import json
import matplotlib.pyplot as plt

def plot_graphs():
    # Load data
    try:
        with open("experiment_results.json", 'r') as f:
            data = json.load(f)
    except FileNotFoundError:
        print("Error: Run 'run_experiment.py' first!")
        return

    rounds = data["rounds"]
    acc = data["accuracy"]
    blocks = data["avg_blocks"]

    # Plot 1: Accuracy Curve
    plt.figure(figsize=(10, 5))
    plt.plot(rounds, acc, marker='o', linestyle='-', color='b', linewidth=2, label='Global Model (Distilled)')
    plt.title('Phase 1: Federated NAS Accuracy (Non-IID)', fontsize=14)
    plt.xlabel('Global Rounds', fontsize=12)
    plt.ylabel('Test Accuracy (%)', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()
    plt.savefig('phase1_accuracy_graph.png')
    print("Saved 'phase1_accuracy_graph.png'")

    # Plot 2: Resource Usage (Blocks)
    plt.figure(figsize=(10, 5))
    plt.plot(rounds, blocks, marker='s', linestyle='--', color='orange', linewidth=2, label='Avg Active Blocks')
    plt.title('Architecture Adaptation over Time', fontsize=14)
    plt.xlabel('Global Rounds', fontsize=12)
    plt.ylabel('Average Active Blocks (Size)', fontsize=12)
    plt.ylim(0, 10)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()
    plt.savefig('phase1_blocks_graph.png')
    print("Saved 'phase1_blocks_graph.png'")
    
    plt.show()

if __name__ == "__main__":
    plot_graphs()