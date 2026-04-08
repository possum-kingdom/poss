from setuptools import setup, find_packages

setup(
    name="poss",
    version="0.1.0",
    description="Poss — a Sora-inspired video diffusion transformer",
    author="Steven De Leon",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.1",
        "torchvision>=0.16",
        "einops>=0.7",
        "transformers>=4.36",
        "accelerate>=0.25",
        "diffusers>=0.25",
        "safetensors>=0.4",
        "omegaconf>=2.3",
        "wandb>=0.16",
        "av>=11.0",
        "pillow>=10.0",
        "tqdm",
    ],
)
