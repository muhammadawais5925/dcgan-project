import os
import torch
import torch.nn as nn

def weights_init(model):
    classname = model.__class__.__name__
    if classname.find("Conv") != -1:
        nn.init.normal_(model.weight.data, 0.0, 0.02)
    elif classname.find("BatchNorm") != -1:
        nn.init.normal_(model.weight.data, 1.0, 0.02)
        nn.init.constant_(model.bias.data, 0)

def save_checkpoint(generator, discriminator, config):
    os.makedirs(config.checkpoint_dir, exist_ok=True)
    torch.save(generator.state_dict(), config.generator_path)
    torch.save(discriminator.state_dict(), config.discriminator_path)
    print(f"Saved: {config.generator_path}")
    print(f"Saved: {config.discriminator_path}")

def load_checkpoint(generator, discriminator, config):
    if os.path.exists(config.generator_path):
        generator.load_state_dict(torch.load(config.generator_path, map_location=config.device))
        print("Generator loaded")
    if discriminator is not None and os.path.exists(config.discriminator_path):
        discriminator.load_state_dict(torch.load(config.discriminator_path, map_location=config.device))
        print("Discriminator loaded")
    return generator, discriminator
