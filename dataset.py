from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from config import Config

def get_dataloader():
    transform = transforms.Compose([
        transforms.Resize(Config.image_size),
        transforms.CenterCrop(Config.image_size),
        transforms.ToTensor(),
        transforms.Normalize([0.5] * Config.channels, [0.5] * Config.channels)
    ])

    if Config.dataset == "mnist":
        dataset = datasets.MNIST(
            root=Config.data_root,
            train=True,
            download=True,
            transform=transform
        )
    else:
        dataset = datasets.ImageFolder(
            root=Config.data_root,
            transform=transform
        )

    return DataLoader(
        dataset,
        batch_size=Config.batch_size,
        shuffle=True,
        num_workers=Config.num_workers
    )
