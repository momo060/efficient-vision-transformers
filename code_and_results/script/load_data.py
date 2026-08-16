import torch
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms


def get_dataloader(dataset_name="cifar10", batch_size=64): 

    if dataset_name.lower() == "mnist":
        transform = transforms.Compose([
            transforms.ToTensor(),  
            transforms.Normalize((0.5,), (0.5,)) 
        ])
        
        
        trainset = torchvision.datasets.MNIST(
            root="./data", train=True, download=True, transform=transform
        )
        testset = torchvision.datasets.MNIST(
            root="./data", train=False, download=True, transform=transform
        )

        
        in_channels = 1
        num_classes = 10

    elif dataset_name == "fashion_mnist":
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])

        trainset = torchvision.datasets.FashionMNIST(
            root="./data", train=True, download=True, transform=transform
        )
        testset = torchvision.datasets.FashionMNIST(
            root="./data", train=False, download=True, transform=transform
        )

        in_channels = 1
        num_classes = 10

    elif dataset_name.lower() == "cifar10":
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5),
                                 (0.5, 0.5, 0.5))
        ])

        trainset = torchvision.datasets.CIFAR10(
            root="./data", train=True, download=True, transform=transform
        )
        testset = torchvision.datasets.CIFAR10(
            root="./data", train=False, download=True, transform=transform
        )

        in_channels = 3
        num_classes = 10

    elif dataset_name == "cifar100":
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5),
                                 (0.5, 0.5, 0.5))
        ])

        trainset = torchvision.datasets.CIFAR100(
            root="./data", train=True, download=True, transform=transform
        )
        testset = torchvision.datasets.CIFAR100(
            root="./data", train=False, download=True, transform=transform
        )

        in_channels = 3
        num_classes = 100

    else:
        raise ValueError("Unsupported dataset")

    train_loader = DataLoader(trainset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(testset, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader, in_channels, num_classes


if __name__ == "__main__":
    datasets = ["cifar10", "cifar100", "mnist", "fashion_mnist"]

    for name in datasets:
        train_loader, test_loader, in_channels, num_classes = get_dataloader(name)
        print(f"{name} loaded successfully! in_channels={in_channels}, num_classes={num_classes}")