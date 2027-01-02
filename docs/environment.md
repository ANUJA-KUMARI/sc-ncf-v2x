# SC-NCF-V2X Development Environment

## Primary development environment

- Operating system: Windows
- Python: 3.10.0
- Virtual environment: `.venv`
- Project dependency specification: `requirements.txt`
- Exact local environment snapshot: `requirements-lock.txt`

## Hardware

- GPU: NVIDIA GeForce RTX 3050 Laptop GPU
- GPU memory: 4 GB
- NVIDIA driver: 580.97

## Deep learning framework

- PyTorch: 2.14.1+cu130
- PyTorch CUDA build: 13.0
- CUDA availability: `True`

## Verification

The following checks were completed in the activated `.venv` environment:

- `torch.cuda.is_available()` returned `True`.
- `torch.cuda.get_device_name(0)` returned `NVIDIA GeForce RTX 3050 4GB Laptop GPU`.

## Reproducibility notes

- `requirements.txt` contains the project's declared dependency ranges.
- `requirements-lock.txt` is generated from the local virtual environment using `python -m pip freeze` and records the exact installed package versions for that environment.
- Do not commit the local `.venv` directory.
- Google Colab is used as a secondary environment. Record its Python, package, and accelerator versions separately when experiments are run there; do not assume they match this laptop environment.
