# Swiggy Care Copilot

An AI-powered customer support copilot integrating machine learning, natural language processing, retrieval-augmented generation, intelligent agent workflows and REST APIs.

# Overview

This capstone project aims to develop an end-to-end customer support system using synthetic food delivery data.

The project is organized into six parts:

| Part | Module |
|---|---|
| A | Data preparation, exploratory data analysis and feature engineering |
| B | Customer segmentation and refund risk prediction |
| C | NLP-based ticket classification and deep learning |
| D | Retrieval-augmented generation and policy retrieval |
| E | Intelligent agent, tools and conversational memory |
| F | FastAPI deployment and performance evaluation |

# Setup

# Prerequisites

- Python 3.11
- Conda
- Git
- Internet connection for initial dependency and embedding model downloads

# Environment creation

```bash
conda create -n swiggy-care --override-channels -c conda-forge python=3.11 pip -y
conda activate swiggy-care
conda env config vars set PYTHONNOUSERSITE=1
conda deactivate
conda activate swiggy-care
python -m pip install -r requirements.txt
```

# How to reproduce

The project is currently under development. Dataset generation, preprocessing, training, evaluation and API execution instructions will be added as each module is implemented and verified.

# Repository layout

```text
Swiggy-Care-Copilot/
├── data/
│   ├── raw/
│   └── processed/
├── docs/
├── models/
├── notebooks/
├── prompts/
├── src/
├── app.py
├── README.md
├── requirements.txt
└── .gitignore
```

# Versions used

| Component | Version |
|---|---|
| Python | 3.11.18 |
| Conda | 25.11.1 |
| NumPy | 2.4.6 |
| Pandas | 3.1.2 |
| Scikit-learn | 1.9.1 |
| PyTorch | 2.16.0+cpu |
| XGBoost | 3.2.0 |
| Sentence Transformers | 6.3.0 |
| FastAPI | 0.168.3 |

Complete dependency versions are recorded in `requirements.txt`.

# Development environment

- Operating system: Windows 11, 64-bit
- Processor: Intel Core i5-13420H
- RAM: 16 GB
- GPU: NVIDIA GeForce RTX 4050 Laptop GPU, 6 GB
- Execution mode: CPU
- IDE: Visual Studio Code
- Version control: Git and GitHub

# Responsible AI

The system uses synthetic data for educational purposes. Refund risk predictions and automated support responses are intended to assist human decision-making rather than replace human oversight.

# Project Details

This is an educational capstone project and is not an official Swiggy product.