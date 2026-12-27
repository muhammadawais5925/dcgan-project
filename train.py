import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision.utils import save_image

from config import Config
from models.generator import Generator
from models.discriminator import Discriminator
from utils.dataset import get_dataloader
from utils.helpers import weights_init, save_checkpoint

def train():
    os.makedirs(Config.output_dir, exist_ok=True)
    os.makedirs(Config.checkpoint_dir, exist_ok=True)

    dataloader = get_dataloader()

    generator = Generator(Config.latent_dim, Config.channels, Config.gen_features).to(Config.device)
    discriminator = Discriminator(Config.channels, Config.disc_features).to(Config.device)

    generator.apply(weights_init)
    discriminator.apply(weights_init)

    criterion = nn.BCELoss()
    opt_gen = optim.Adam(generator.parameters(), lr=Config.lr, betas=(Config.beta1, Config.beta2))
    opt_disc = optim.Adam(discriminator.parameters(), lr=Config.lr, betas=(Config.beta1, Config.beta2))

    fixed_noise = torch.randn(64, Config.latent_dim, 1, 1, device=Config.device)

    for epoch in range(Config.epochs):
        for i, (real, _) in enumerate(dataloader):
            real = real.to(Config.device)
            batch_size = real.size(0)

            # Train Discriminator
            noise = torch.randn(batch_size, Config.latent_dim, 1, 1, device=Config.device)
            fake = generator(noise)

            disc_real = discriminator(real)
            disc_fake = discriminator(fake.detach())

            loss_disc = criterion(disc_real, torch.ones_like(disc_real)) + criterion(disc_fake, torch.zeros_like(disc_fake))

            discriminator.zero_grad()
            loss_disc.backward()
            opt_disc.step()

            # Train Generator
            output = discriminator(fake)
            loss_gen = criterion(output, torch.ones_like(output))

            generator.zero_grad()
            loss_gen.backward()
            opt_gen.step()

            if i % 100 == 0:
                print(f"Epoch [{epoch+1}/{Config.epochs}] Batch {i}/{len(dataloader)} "
                      f"Loss D: {loss_disc.item():.4f} Loss G: {loss_gen.item():.4f}")

        with torch.no_grad():
            fake = generator(fixed_noise)
            save_image(fake, f"{Config.output_dir}/epoch_{epoch+1}.png", normalize=True)

        save_checkpoint(generator, discriminator, Config)

    print("Training complete!")

if __name__ == "__main__":
    train()
