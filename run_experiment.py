import torch
import copy
import numpy as np
import json
import os
from tqdm import tqdm
from models.supernet import Supernet
from core.dataset import FederatedDataManager
from core.profiler import ResourceProfiler
from core.search import EvolutionarySearcher
from core.trainer import LocalTrainer, KDAggregator

def save_results(history, filename="experiment_results.json"):
    with open(filename, 'w') as f:
        json.dump(history, f)

def run_long_experiment():
    # --- OVERNIGHT CONFIGURATION ---
    ROUNDS = 20           # Enough to see a clear upward trend
    CLIENTS_PER_ROUND = 5 # More clients = more stable updates
    EPOCHS = 1            # Keep local epochs low to speed up rounds
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"--- Starting Overnight Experiment on {device} ---")

    # Initialization
    dm = FederatedDataManager(n_clients=20, alpha=0.1) # 20 Total Clients
    global_model = Supernet(n_classes=10).to(device)
    trainer = LocalTrainer(device=device)
    aggregator = KDAggregator(device=device)
    
    # Assign Tiers
    client_tiers = {}
    tiers = ["High", "Medium", "Low", "Ultra-low"]
    for i in range(20):
        client_tiers[i] = tiers[i % 4]
    
    # Data Logging
    history = {
        "rounds": [],
        "accuracy": [],
        "avg_blocks": [] # Track if model size stabilizes
    }

    global_pbar = tqdm(range(ROUNDS), desc="Experiment Progress", unit="round", ncols=100)
    
    for round_idx in global_pbar:
        round_weights = []
        round_configs = []
        round_active_blocks = []
        
        # Select Clients
        selected_clients = np.random.choice(range(20), CLIENTS_PER_ROUND, replace=False)
        
        # --- CLIENT PHASE ---
        for client_id in selected_clients:
            tier = client_tiers[client_id]
            
            # NAS & Train
            local_model = copy.deepcopy(global_model)
            local_model.to(device)
            
            searcher = EvolutionarySearcher(local_model, tier, generations=3, pop_size=10)
            best_config = searcher.search()
            
            local_model.set_active_config(best_config)
            train_loader = dm.get_dataloader(client_id, batch_size=32)
            w, _, _ = trainer.train(local_model, train_loader, epochs=EPOCHS)
            
            round_weights.append(w)
            round_configs.append(best_config)
            round_active_blocks.append(sum(best_config))

        # --- SERVER PHASE ---
        global_pbar.set_description(f"R{round_idx+1}: Distilling")
        
        # Reconstruct Teachers
        teacher_models = [Supernet(n_classes=10).to(device) for _ in round_weights]
        for i, m in enumerate(teacher_models):
            m.load_state_dict(round_weights[i])
            
        # Distill
        proxy_loader = dm.get_test_loader(batch_size=100)
        new_weights = aggregator.distill(global_model, teacher_models, round_configs, proxy_loader, epochs=1)
        global_model.load_state_dict(new_weights)
        
        # --- EVALUATION ---
        global_pbar.set_description(f"R{round_idx+1}: Evaluating")
        global_model.set_active_config([True] * 10)
        test_loader = dm.get_test_loader()
        acc = trainer.evaluate(global_model, test_loader)
        
        # Save Stats
        history["rounds"].append(round_idx + 1)
        history["accuracy"].append(acc)
        history["avg_blocks"].append(np.mean(round_active_blocks))
        
        # Auto-save every round
        save_results(history)
        
        tqdm.write(f"Round {round_idx+1} | Acc: {acc:.2f}% | Avg Blocks: {np.mean(round_active_blocks):.1f}")

    print("\n[DONE] Results saved to 'experiment_results.json'")

if __name__ == "__main__":
    run_long_experiment()