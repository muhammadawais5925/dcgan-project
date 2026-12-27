import torch

class Config:
    # Dataset
    dataset = "mnist"  # "mnist" or "custom"
    data_root = "./data"
    image_size = 64
    channels = 1  # 1 for MNIST, 3 for color images
    batch_size = 128
    num_workers = 2

    # Model
    latent_dim = 100
    gen_features = 64
    disc_features = 64

    # Training
    epochs = 50
    lr = 0.0002
    beta1 = 0.5
    beta2 = 0.999
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Paths
    checkpoint_dir = "./checkpoints"
    output_dir = "./outputs"
    generator_path = "./checkpoints/generator.pth"
    discriminator_path = "./checkpoints/discriminator.pth"
