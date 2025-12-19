import torch
import numpy as np
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset

class FederatedDataManager:
    def __init__(self, data_root='./data', n_clients=100, alpha=0.1):
        """
        Manages the non-IID data partitioning for CIFAR-10.
        :param data_root: Path to store/load data
        :param n_clients: Number of simulated clients (100)
        :param alpha: Dirichlet parameter (0.1 = high heterogeneity, 10 = uniform)
        """
        self.data_root = data_root
        self.n_clients = n_clients
        self.alpha = alpha
        
        # 1. Define standard CIFAR-10 transforms
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])

        # 2. Load the full dataset
        print(f"Loading CIFAR-10 from {data_root}...")
        self.train_set = datasets.CIFAR10(root=data_root, train=True, download=True, transform=self.transform)
        self.test_set = datasets.CIFAR10(root=data_root, train=False, download=True, transform=self.transform)
        
        # 3. Partition the data immediately
        print(f"Partitioning data among {n_clients} clients (Alpha={alpha})...")
        self.client_indices = self._partition_data_dirichlet()

    def _partition_data_dirichlet(self):
        """
        Splits data using Dirichlet distribution so clients have skewed label distributions.
        """
        n_classes = 10
        # Get all labels from the dataset
        labels = np.array(self.train_set.targets)
        data_indices = np.arange(len(labels))
        
        # This list will hold the list of indices for each client
        client_indices = [[] for _ in range(self.n_clients)]

        # We partition specific indices class-by-class to ensure we use all data
        for k in range(n_classes):
            # Get indices for all images of class k (e.g., all cars)
            idx_k = data_indices[labels == k]
            np.random.shuffle(idx_k)
            
            # Sample proportions for each client from Dirichlet ~ Dir(alpha)
            # This determines how much of class k each client gets
            proportions = np.random.dirichlet(np.repeat(self.alpha, self.n_clients))
            
            # Balance small proportions to avoid empty clients (optional stability tweak)
            proportions = np.array([p * (len(idx_j) < len(self.train_set) / self.n_clients) 
                                    for p, idx_j in zip(proportions, client_indices)])
            proportions = proportions / proportions.sum()
            
            # Calculate split points
            proportions = (np.cumsum(proportions) * len(idx_k)).astype(int)[:-1]
            
            # Split the class k indices into chunks
            idx_k_split = np.split(idx_k, proportions)
            
            # Assign chunks to clients
            for client_id, idx_batch in enumerate(idx_k_split):
                client_indices[client_id].extend(idx_batch.tolist())

        return client_indices

    def get_dataloader(self, client_id, batch_size=32):
        """
        Returns a DataLoader for a specific client.
        """
        if client_id >= self.n_clients:
            raise ValueError(f"Client ID {client_id} out of range (0-{self.n_clients-1})")
            
        indices = self.client_indices[client_id]
        
        # Create a Subset of the main dataset
        subset = Subset(self.train_set, indices)
        
        return DataLoader(subset, batch_size=batch_size, shuffle=True)
        
    def get_test_loader(self, batch_size=100):
        # Global test set (for server evaluation)
        return DataLoader(self.test_set, batch_size=batch_size, shuffle=False)