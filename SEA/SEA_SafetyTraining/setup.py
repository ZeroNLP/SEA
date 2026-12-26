from pathlib import Path

from setuptools import find_packages, setup


ROOT = Path(__file__).parent


def read_requirements():
    return [
        line.strip()
        for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]


setup(
    name="sea-safety-training",
    version="0.1.0",
    description="Standalone multimodal safety training code for SEA",
    package_dir={"": "src"},
    packages=find_packages("src"),
    python_requires=">=3.9",
    install_requires=read_requirements(),
    entry_points={"console_scripts": ["sea-safety-train=sea_safety_training.cli:main"]},
)
