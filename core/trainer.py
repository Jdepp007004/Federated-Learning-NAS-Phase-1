import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from tqdm import tqdm

class LocalTrainer:
    def __init__(self, device='cpu'):
        self.device = device
        self.criterion = nn.CrossEntropyLoss()

    def train(self, model, loader, epochs=1, learning_rate=0.01):
        """
        Trains the currently active subnet for a few epochs.
        """
        model.to(self.device)
        model.train()
        
        # [CRITICAL] Only optimize parameters that are ACTIVE in the subnet.
        # This prevents 'weight decay' from corrupting the skipped layers.
        active_params = []
        for name, param in model.named_parameters():
            if param.requires_grad:
                active_params.append(param)
        
        optimizer = optim.SGD(active_params, lr=learning_rate, momentum=0.9, weight_decay=4e-5)
        
        epoch_loss = 0
        correct = 0
        total = 0

        for epoch in range(epochs):
            batch_loss = 0
            
            # Inner progress bar for batches (leave=False makes it disappear after completion)
            pbar = tqdm(loader, desc=f"    [Train] Epoch {epoch+1}", leave=False, ncols=100)
            
            for batch_idx, (data, target) in enumerate(pbar):
                data, target = data.to(self.device), target.to(self.device)
                
                optimizer.zero_grad()
                output = model(data)
                loss = self.criterion(output, target)
                loss.backward()
                optimizer.step()
                
                batch_loss += loss.item()
                
                # Accuracy tracking
                _, predicted = output.max(1)
                total += target.size(0)
                correct += predicted.eq(target).sum().item()
                
                pbar.set_postfix({'loss': f'{loss.item():.4f}'})

            epoch_loss += batch_loss / len(loader)

        acc = 100. * correct / total
        return model.state_dict(), epoch_loss, acc

    def evaluate(self, model, loader):
        """
        Tests the model's accuracy on the provided loader.
        """
        model.to(self.device)
        model.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for data, target in tqdm(loader, desc="    [Eval] Global Model", leave=False, ncols=100):
                data, target = data.to(self.device), target.to(self.device)
                output = model(data)
                _, predicted = output.max(1)
                total += target.size(0)
                correct += predicted.eq(target).sum().item()
        
        return 100. * correct / total


class KDAggregator:
    def __init__(self, device='cpu'):
        self.device = device
        self.kl_div_loss = nn.KLDivLoss(reduction='batchmean')

    def distill(self, global_model, teacher_models, teacher_configs, proxy_loader, epochs=1):
        """
        Aggregates knowledge from heterogeneous Teachers into the Global Student
        using Ensemble Knowledge Distillation.
        """
        global_model.to(self.device)
        global_model.train()
        
        # Student learns to be the "Largest" possible network
        global_model.set_active_config([True] * len(global_model.cfgs))
        
        optimizer = optim.SGD(global_model.parameters(), lr=0.01, momentum=0.9)
        
        # print("    [Server] Distilling knowledge from clients...")
        
        for epoch in range(epochs):
            # Inner progress bar for Distillation
            pbar = tqdm(proxy_loader, desc=f"    [Distill] Epoch {epoch+1}", leave=False, ncols=100)
            
            for data, _ in pbar: # Ignore ground truth labels
                data = data.to(self.device)
                optimizer.zero_grad()
                
                # --- A. Get Teacher Predictions (Ensemble) ---
                teacher_logits = []
                with torch.no_grad():
                    for i, teacher in enumerate(teacher_models):
                        teacher.to(self.device)
                        teacher.eval()
                        teacher.set_active_config(teacher_configs[i])
                        out = teacher(data)
                        teacher_logits.append(out)
                
                # Stack and Average: [n_teachers, batch, 10] -> [batch, 10]
                ensemble_logits = torch.stack(teacher_logits).mean(dim=0)
                
                # --- B. Get Student Prediction ---
                student_logits = global_model(data)
                
                # --- C. Calculate KD Loss ---
                T = 1.0 # Temperature
                loss = self.kl_div_loss(
                    F.log_softmax(student_logits / T, dim=1),
                    F.softmax(ensemble_logits / T, dim=1)
                )
                
                loss.backward()
                optimizer.step()
                
                pbar.set_postfix({'kd_loss': f'{loss.item():.4f}'})

        return global_model.state_dict()