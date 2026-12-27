# DCGAN Project

Deep Convolutional Generative Adversarial Network (DCGAN) implemented in PyTorch.

## Project Structure

```
dcgan_project/
├── config.py
├── main.py
├── train.py
├── generate.py
├── requirements.txt
├── models/
│   ├── __init__.py
│   ├── generator.py
│   └── discriminator.py
├── utils/
│   ├── __init__.py
│   ├── dataset.py
│   └── helpers.py
├── data/
├── checkpoints/
└── outputs/
```

## Installation

```bash
pip install -r requirements.txt
```

## Training

```bash
python train.py
```
or
```bash
python main.py --mode train
```

## Generate Images

```bash
python generate.py
```
or
```bash
python main.py --mode generate
```

## Notes
- Default dataset is MNIST, it will download automatically.
- Generated images are saved in `outputs/`
- Model weights are saved in `checkpoints/`
- For color images, change `channels = 3` and `dataset = "custom"` in `config.py`
