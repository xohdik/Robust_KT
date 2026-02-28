"""Setup script for Robust Multimodal GKT."""

from setuptools import setup, find_packages

setup(
    name='robust_gkt',
    version='1.0.0',
    description='Robust Multimodal Graph Knowledge Tracing',
    author='Your Name',
    packages=find_packages(),
    python_requires='>=3.8',
    install_requires=[
        'torch>=1.9.0',
        'numpy>=1.19.5',
        'pandas>=1.3.0',
        'scikit-learn>=0.24.2',
        'tqdm>=4.62.0',
        'pyyaml>=5.4.1',
        'matplotlib>=3.4.0',
        'seaborn>=0.11.0',
        'tensorboard>=2.7.0',
    ],
)