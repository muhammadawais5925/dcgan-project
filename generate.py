import os
import torch
from torchvision.utils import save_image

from config import Config
from models.generator import Generator
from utils.helpers import load_checkpoint

def generate(num_images=64, output_file="./outputs/generated.png"):
    os.makedirs(Config.output_dir, exist_ok=True)

    generator = Generator(Config.latent_dim, Config.channels, Config.gen_features).to(Config.device)
    generator, _ = load_checkpoint(generator, None, Config)
    generator.eval()

    with torch.no_grad():
        noise = torch.randn(num_images, Config.latent_dim, 1, 1, device=Config.device)
        fake_images = generator(noise)
        save_image(fake_images, output_file, normalize=True)

    print(f"Generated images saved to {output_file}")

if __name__ == "__main__":
    generate()
