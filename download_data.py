import torchvision
import os

def download_cifar10():
    # Define the path to the 'data' folder
    data_path = './data'
    
    # Create directory if it doesn't exist
    if not os.path.exists(data_path):
        os.makedirs(data_path)
        print(f"Created directory: {data_path}")

    print(f"Downloading CIFAR-10 dataset to {os.path.abspath(data_path)}...")

    # This command downloads CIFAR-10 to the folder
    train_set = torchvision.datasets.CIFAR10(root=data_path, train=True, download=True)
    test_set = torchvision.datasets.CIFAR10(root=data_path, train=False, download=True)

    print("\n[SUCCESS] CIFAR-10 dataset installed and verified.")
    print(f"Training samples: {len(train_set)}")
    print(f"Testing samples: {len(test_set)}")

if __name__ == "__main__":
    download_cifar10()