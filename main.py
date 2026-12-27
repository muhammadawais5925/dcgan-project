import argparse
from train import train
from generate import generate

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DCGAN Project")
    parser.add_argument("--mode", choices=["train", "generate"], default="train")
    args = parser.parse_args()

    if args.mode == "train":
        train()
    else:
        generate()
