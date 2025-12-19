import torch
import copy
import numpy as np
from tqdm import tqdm
from models.supernet import Supernet
from core.dataset import FederatedDataManager
from core.profiler import ResourceProfiler
from core.search import EvolutionarySearcher
from core.trainer import LocalTrainer, KDAggregator

def run_federated_simulation():
    # --- SETTINGS ---
    ROUNDS = 5           # Total Global Rounds
    CLIENTS_PER_ROUND = 3 # Clients per round
    EPOCHS = 1           # Local Epochs
    
    # Check device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"--- Running Federated Simulation on {device} ---")

    # 1. INITIALIZATION
    print("[1/4] Initializing Data and Supernet...")
    dm = FederatedDataManager(n_clients=10, alpha=0.1)
    global_model = Supernet(n_classes=10).to(device)
    
    trainer = LocalTrainer(device=device)
    aggregator = KDAggregator(device=device)
    
    # 2. ASSIGN RESOURCE TIERS
    client_tiers = {}
    tiers = ["High", "Medium", "Low", "Ultra-low"]
    for i in range(10):
        client_tiers[i] = tiers[i % 4]
    
    print(f"[2/4] Starting Federated NAS Loop ({ROUNDS} Rounds)...")

    # --- 3. GLOBAL PROGRESS BAR ---
    # This bar tracks the entire simulation timeline
    global_pbar = tqdm(range(ROUNDS), desc="Total Simulation Progress", unit="round", ncols=100)
    
    for round_idx in global_pbar:
        
        # Containers for the round
        round_weights = []
        round_configs = []
        
        selected_clients = np.random.choice(range(10), CLIENTS_PER_ROUND, replace=False)
        
        # Use tqdm.write so print statements don't break the progress bar layout
        # tqdm.write(f"\n--- Round {round_idx+1} Started ---")
        
        # --- CLIENT PHASE ---
        for client_id in selected_clients:
            tier = client_tiers[client_id]
            
            # A. Prepare Local Model
            local_model = copy.deepcopy(global_model)
            local_model.to(device)
            
            # B. Search for Architecture (NAS)
            # We assume Search is fast enough to not need a bar, or searcher has its own prints
            # tqdm.write(f"  > Client {client_id} ({tier}) searching subnet...")
            searcher = EvolutionarySearcher(local_model, tier, generations=3, pop_size=10)
            best_config = searcher.search() # This might print logs
            
            # Activate and Train
            local_model.set_active_config(best_config)
            
            train_loader = dm.get_dataloader(client_id, batch_size=32)
            w, loss, acc = trainer.train(local_model, train_loader, epochs=EPOCHS)
            
            # Store results
            round_weights.append(w)
            round_configs.append(best_config)
            
            # Optional: Log specific client results
            # tqdm.write(f"    Client {client_id}: Blocks={sum(best_config)} | Acc={acc:.1f}%")

        # --- SERVER PHASE (DISTILLATION) ---
        global_pbar.set_description(f"Round {round_idx+1}: Aggregating (Distillation)")
        
        # 1. Reconstruct Teachers
        teacher_models = []
        for w in round_weights:
            t_model = Supernet(n_classes=10)
            t_model.load_state_dict(w)
            teacher_models.append(t_model)
            
        # 2. Proxy Data (Test set as proxy)
        proxy_loader = dm.get_test_loader(batch_size=100)
        
        # 3. Run Distillation
        new_global_weights = aggregator.distill(
            global_model, 
            teacher_models, 
            round_configs, 
            proxy_loader, 
            epochs=1
        )
        
        global_model.load_state_dict(new_global_weights)
        
        # --- GLOBAL EVALUATION ---
        global_pbar.set_description(f"Round {round_idx+1}: Evaluating")
        
        global_model.set_active_config([True] * 10) 
        test_loader = dm.get_test_loader()
        test_acc = trainer.evaluate(global_model, test_loader)
        
        tqdm.write(f"Round {round_idx+1} Complete | Global Acc: {test_acc:.2f}%")

    print("\n[SUCCESS] Federated Simulation Complete.")

if __name__ == "__main__":
    run_federated_simulation()