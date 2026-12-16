from pathlib import Path

from setuptools import find_packages, setup


setup(
    name="vecshape",
    version="0.1.0",
    description="Image-conditioned Stage 1 shape generation",
    long_description=Path(__file__).with_name("README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    license_expression="MIT AND LicenseRef-Tencent-Hunyuan-FlashVDM",
    license_files=["LICENSE", "NOTICE"],
    python_requires=">=3.11",
    packages=find_packages(include=["vecshape", "vecshape.*"]),
    install_requires=[
        "torch>=2.5",
        "torchvision>=0.20",
        "transformers>=4.56",
        "huggingface-hub>=0.34",
        "safetensors>=0.4",
        "numpy>=1.26",
        "Pillow>=10",
        "opencv-python-headless>=4.8",
        "scikit-image>=0.22,<0.27",
        "trimesh>=4.5",
        "pyfqmr",
        "timm>=1.0",
        "kornia>=0.7",
        "einops>=0.8",
        "tqdm",
    ],
    extras_require={
        "nvidia": ["flash-attn>=2.7,<3"],
    },
)
