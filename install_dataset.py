import torchvision
import os

# Define the path to the 'data' folder created by the setup script
data_path = './data'

print(f"Checking for dataset in {os.path.abspath(data_path)}...")

# This command downloads CIFAR-10 to the folder if not present
train_set = torchvision.datasets.CIFAR10(
    root=data_path, 
    train=True, 
    download=True
)

test_set = torchvision.datasets.CIFAR10(
    root=data_path, 
    train=False, 
    download=True
)

print("\nSUCCESS: CIFAR-10 dataset installed and verified.")
print(f"Training samples: {len(train_set)}")
print(f"Testing samples: {len(test_set)}")