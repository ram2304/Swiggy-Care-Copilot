# Swiggy Care Copilot

## Overview

Swiggy Care Copilot is an educational AI-powered customer support system that predicts refund risk, classifies support tickets and answers customer questions using a synthetic policy handbook.

The project integrates machine learning, natural language processing, retrieval-augmented generation, an intelligent agent with memory and FastAPI.

This project uses synthetic data and is not an official Swiggy product.

| Part | Description |
|---|---|
| A | Data preparation, EDA and feature engineering |
| B | Customer segmentation and refund risk prediction |
| C | NLP and deep learning for ticket classification |
| D | RAG and policy retrieval |
| E | Intelligent agent, tools and conversation memory |
| F | FastAPI, prediction benchmarking and responsible AI |

### Dataset

| Item | Count |
|---|---:|
| Raw order rows | 4080 |
| Duplicate rows | 80 |
| Unique orders | 4000 |
| Unique customers | 1048 |
| Refund requests among unique orders | 427 |
| Missing restaurant ratings in raw data | 169 |
| Missing customer ages in raw data | 195 |
| Support tickets | 900 |
| Ticket categories | 6 |
| Policy sections | 12 |

The refund rate among unique orders is 10.675%.

## Setup

### Prerequisites

- Python 3.11
- Conda
- Git
- Internet connection for initial dependency and embedding model downloads

### Environment creation

```bash
conda create -n swiggy-care --override-channels -c conda-forge python=3.11 pip -y
conda activate swiggy-care
conda env config vars set PYTHONNOUSERSITE=1
conda deactivate
conda activate swiggy-care
python -m pip install -r requirements.txt
```

The project runs locally using free Python libraries and the all-MiniLM-L6-v2 embedding model.

No paid API, API key or cloud deployment is required.

## How to reproduce

Run the following commands from the repository root after activating the environment.

### Part A - Data preparation

```bash
python -m src.generate_data
python -m src.data
python -m src.features
```

### Part B - Machine learning

```bash
python -m src.segments
python -m src.train
python -m src.predict
```

### Part C - Ticket classification

```bash
python -m src.text
```

### Part D - Retrieval-augmented generation

```bash
python -m src.rag
```

The policy answering system uses a deterministic mock LLM implemented in Python.

### Part E - Intelligent agent

```bash
python -m src.agent
```

### Part F - FastAPI

Start the server:

```bash
conda run -n swiggy-care python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Available endpoints:

| Method | Endpoint | Purpose |
|---|---|---|
| GET | /health | Service health and model version |
| POST | /predict-risk | Refund risk probability and flag |
| POST | /triage | Ticket category and confidence |
| POST | /ask | Agent response and execution trace |

Swagger UI is available locally at 127.0.0.1:8000/docs.

Keep the server running and execute the following command in a second terminal:

```bash
conda run -n swiggy-care python app.py
```

This generates the API request log and prediction benchmark in docs/api_log.md.

## Repository layout

```text
Swiggy-Care-Copilot/
├── README.md
├── requirements.txt
├── app.py
├── .gitignore
├── data/
│   ├── raw/
│   │   ├── orders.csv
│   │   ├── tickets.csv
│   │   └── policies.md
│   └── processed/
│       ├── orders_clean.csv
│       ├── orders_features.csv
│       ├── customer_segments.csv
│       ├── orders_model.csv
│       ├── risk_predictions.csv
│       └── policy_store.json
├── notebooks/
├── src/
│   ├── generate_data.py
│   ├── data.py
│   ├── features.py
│   ├── segments.py
│   ├── train.py
│   ├── predict.py
│   ├── text.py
│   ├── rag.py
│   ├── llm.py
│   ├── tools.py
│   ├── memory.py
│   └── agent.py
├── models/
│   ├── segmenter.pkl
│   ├── model_v1.pkl
│   ├── model_v2.pkl
│   ├── ticket_tfidf_v1.pkl
│   ├── ticket_mlp_v1.pt
│   └── model_registry.md
├── prompts/
│   └── system_prompt.md
└── docs/
    ├── data_audit.md
    ├── eda_findings.md
    ├── modelling_report.md
    ├── text_report.md
    ├── rag_report.md
    ├── agent_report.md
    └── api_log.md
```

## Versions used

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

Complete dependency versions are recorded in requirements.txt.

The project was implemented using Visual Studio Code, Conda, Git and GitHub, with CPU-based execution.

## Results summary

### Part A - Data preparation

| Metric | Result |
|---|---:|
| Raw orders | 4080 |
| Cleaned orders | 4000 |
| Missing values after cleaning | 0 |
| High-value orders flagged | 410 |
| Feature dataset columns | 40 |

### Part B - Machine learning

K-Means identified three customer segments with a silhouette score of 0.7000.

The champion refund risk model is Tuned XGBoost.

| Metric | Result |
|---|---:|
| Mean cross-validation ROC-AUC | 0.7736 |
| Test ROC-AUC | 0.7941 |
| Accuracy at threshold 0.5 | 0.9150 |
| Precision at threshold 0.5 | 0.9474 |
| Recall at threshold 0.5 | 0.2118 |
| F1-score at threshold 0.5 | 0.3462 |
| Selected risk threshold | 0.2 |
| Precision at threshold 0.2 | 0.3980 |
| Recall at threshold 0.2 | 0.4588 |
| F1-score at threshold 0.2 | 0.4262 |
| Default threshold cost (INR) | 8055 |
| Selected threshold cost (INR) | 6405 |
| Estimated cost reduction | 20.48% |

The cost reduction is calculated on the synthetic test set used for threshold selection. Independent future validation is required.

### Part C - Ticket classification

| Classifier | Macro-F1 |
|---|---:|
| TF-IDF + Logistic Regression | 0.9500 |
| Sentence embeddings + PyTorch MLP | 0.9779 |

The MLP was selected as the ticket classifier.

### Part D - Policy retrieval

| Retrieval method | Hit@1 | Hit@3 |
|---|---:|---:|
| Section-based semantic retrieval | 83.33% | 91.67% |
| Fixed-size semantic retrieval | 83.33% | 91.67% |
| Keyword retrieval | 41.67% | 66.67% |

- Correct in-scope policy answers: 10/12.
- Incorrect in-scope refusals: 0/12.
- Correct out-of-scope refusals: 3/3.

### Part E - Agent and memory

| Evaluation | Result |
|---|---|
| Scripted conversation | 12 turns |
| Scenario evaluation | 8/8 passed |
| Memory validation | 3/3 passed |
| Invalid-input validation | 3/3 passed |

### Part F - API performance

| Mode | Orders | Total time (ms) | Per-order time (ms) |
|---|---:|---:|---:|
| Real-time | 100 | 3059.2796 | 30.5928 |
| Batch | 4000 | 93.2717 | 0.0233 |

All nine API request tests passed.

Single and batch prediction consistency was validated successfully.

The measured execution times depend on hardware, caching and system load.

Detailed results are available in the Markdown reports under docs/.

## Model card

### Intended use

The system assists customer care teams by:

- Identifying orders with elevated refund risk.
- Routing support tickets to appropriate categories.
- Answering questions using the supplied policy handbook.
- Providing contextual support through tools and conversation memory.

### Training data

All orders, tickets and policies are synthetic. No real Swiggy customer information is used.

The refund risk model uses an 80/20 stratified train-test split with random_state=42.

### Model and metrics

The champion model is Tuned XGBoost, stored in models/model_v2.pkl.

Its test ROC-AUC is 0.7941 and its operational threshold is 0.2.

The threshold was selected to minimize the assumed business cost of false positives and false negatives.

### Fairness evaluation

Results at the selected threshold:

| City tier | Orders | Actual refunds | Predicted risky rate | Recall | Precision |
|---|---:|---:|---:|---:|---:|
| Metro | 634 | 67 | 10.73% | 44.78% | 44.12% |
| Tier-2 | 166 | 18 | 18.07% | 50.00% | 30.00% |

The absolute precision gap is 0.1412, exceeding the illustrative tolerance of 0.10.

This requires further investigation. The subgroup sizes are unequal, and these results do not establish real-world fairness.

Additional representative data and independent evaluation would be required before deployment.

### Known limitations

- Synthetic data may not represent real customer behaviour.
- Refund requests are relatively uncommon, making accuracy alone misleading.
- Cleaning and segmentation statistics use the full dataset as a capstone simplification.
- The operating threshold was selected on the test set.
- Delivery-time features are available after or during fulfilment, not necessarily at order placement.
- Policy retrieval answered 10 of 12 in-scope questions correctly.
- The deterministic mock LLM does not have the general capabilities of a real language model.
- Conversation memory is local and is not designed as persistent production storage.
- No production monitoring or deployment has been performed.

### Human oversight

The system provides decision support only.

A human care representative must review high-risk predictions, compensation eligibility, uncertain policy answers and any proposed refund decision.

The system must not automatically approve or deny a real refund solely based on model output.

## Monitoring and retraining

The following are proposed monitoring rules for a future production system.

| Signal | Monitoring trigger |
|---|---|
| Refund rate | Changes by more than 3 percentage points from the reference rate for two consecutive weeks |
| Delivery delay | Median delivery delay increases by more than 20% for two consecutive weeks |
| Ticket category distribution | Any category changes by more than 10 percentage points |
| Refund model performance | ROC-AUC falls below 0.75 on newly labelled data |
| Ticket classification | Macro-F1 falls below 0.90 |
| Fairness | Absolute recall or precision gap exceeds 0.10 |

When a trigger occurs, investigate data quality and distribution changes before retraining.

Retrain using updated representative data, evaluate on independent validation data and compare performance and fairness before replacing the current model.

These triggers are proposed operational rules, not an active monitoring system.

## Versioning

This capstone stores source code, synthetic datasets, trained models, prompts, dependency versions and reports in Git as required by the submission guidelines.

For a larger production system:

- Git should manage source code, configuration, prompts and documentation.
- DVC or an equivalent system should manage large datasets, model files and training artifacts.
- Each model version should be associated with its training dataset, configuration, dependency versions and evaluation results.

Code alone cannot reproduce a trained model if its original data, preprocessing statistics, hyperparameters or software environment are unavailable.

| Version | Model | Test ROC-AUC |
|---|---|---:|
| v1 | Logistic Regression | 0.7898 |
| v2 | Tuned XGBoost | 0.7941 |

The model registry is maintained in models/model_registry.md.

## Responsible AI checklist

| Item | Status | Evidence or reason |
|---|---|---|
| Data representativeness | Not met | Synthetic data cannot establish real-world representativeness |
| Missing data and outliers handled | Met | docs/data_audit.md |
| Bias evaluated on all groups | Not met | City-tier evaluation is completed, but other demographic and intersectional groups have not been evaluated |
| Stability under cross-validation | Met | Five-fold CV and overfitting analysis in docs/modelling_report.md |
| Explainability | Met | Regularization and feature importance in docs/modelling_report.md |
| Privacy | Met | Synthetic data only; no real customer information |
| Human oversight for high-risk decisions | Met | Human oversight rule in the model card |
| Continuous monitoring | Not met | Monitoring triggers are documented but production monitoring is not implemented |

## Educational Purpose and Disclaimer

The checklist describes the scope and limitations of this educational prototype. It does not claim production readiness.
This project simulates AI-powered customer support workflows commonly used in food delivery applications.
It is developed purely for educational purposes using synthetic data.
It is not affiliated with or endorsed by Swiggy or any other food delivery company.