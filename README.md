# CN Tower Review Intelligence: LLM-Based Sentiment Pipeline

## Overview

This project builds an end-to-end NLP pipeline to analyze customer reviews for the CN Tower restaurant using Large Language Models (LLMs) and transformer-based architectures.

The focus of this work is on:
- synthetic data generation using LLMs
- transformer-based sentiment modeling
- lightweight ensemble inference
- explainable AI using SHAP

This project demonstrates how modern NLP techniques can be applied to improve sentiment analysis performance while maintaining interpretability and scalability.

---

## My Contribution

This repository contains **my individual contribution** to a team project.

I was responsible for the **LLM and modeling pipeline**, including:

- Synthetic review generation using fine-tuned DistilGPT-2
- Data preparation and feature engineering for NLP models
- Training and benchmarking transformer models (DistilBERT, DeBERTa, TinyBERT)
- Designing a lightweight ensemble model for inference
- Applying SHAP for explainability and model interpretation

The **interactive dashboard/UI** was developed separately by a teammate.

👉 Dashboard Repository:  
https://github.com/DatabyRose/Sentiment-Intelligence-Dashboard

---

## Project Pipeline

### Stage 1 — Data Preparation
- Cleaned and filtered real CN Tower reviews
- Converted ratings into binary sentiment labels

### Stage 2 — Data Augmentation
- Balanced dataset using augmentation techniques
- Prepared model-ready dataset

### Stage 3 — LLM + Modeling (My Contribution)

#### 1. Synthetic Data Generation
- Fine-tuned **DistilGPT-2**
- Generated large-scale synthetic reviews with:
  - rating conditioning
  - sentiment conditioning
- Evaluated quality using:
  - perplexity
  - sentiment consistency
  - lexical and semantic diversity
  - topic modeling

#### 2. Transformer Model Benchmarking
Trained and evaluated:
- DistilBERT (baseline)
- DeBERTa
- TinyBERT

#### 3. Ensemble Model (Final)
- Built **DistilBERT + TinyBERT ensemble**
- Used logit averaging for prediction
- Selected for:
  - strong performance
  - low computational cost
  - deployment feasibility

#### 4. Explainability (SHAP)
- Applied SHAP to interpret predictions
- Identified key tokens influencing sentiment
- Validated model reasoning against human interpretation

---
## Repository Structure

```text
cn-tower-llm-sentiment-pipeline/
├── README.md
├── requirements.txt
├── .gitignore
│
├── data/
│   ├── README.md
│   └── processed/
│       └── stage2_nlpaug_synonym_balanced.parquet
│
├── docs/
│   └── contribution_note.md
│
├── notebooks/
│   ├── 01_synthetic_review_generation.ipynb
│   ├── 02_model_benchmarking_pipeline.ipynb
│   ├── 03_model_evaluation.ipynb
│   ├── 04_ensemble_inference.ipynb
│   └── 05_shap_explainability.ipynb
│
└── outputs/
```
---

## Key Techniques

### LLM & Text Generation
- DistilGPT-2 fine-tuning
- Prompt conditioning (rating + sentiment tokens)

### Machine Learning
- Transformer models (DistilBERT, DeBERTa, TinyBERT)
- Ensemble learning (logit averaging)

### Evaluation
- Accuracy, Precision, Recall, F1-score
- Perplexity (fluency)
- Sentiment consistency
- Diversity metrics (TTR, semantic similarity)

### Explainability
- SHAP (token-level interpretation)
- Confusion matrix analysis

---
## Environment & Versions

This project was developed and tested using the following environment configuration.  
Exact versions are provided for reproducibility.

| Component              | Version       |
|-----------------------|--------------|
| **Python**            | **3.10.\***  |
| Transformers          | **4.38.2**   |
| Accelerate            | **0.28.0**   |
| Tokenizers            | **0.15.2**   |
| Datasets              | **2.19.1**   |
| Sentence Transformers | **2.6.1**    |
| HuggingFace Hub       | **0.21.4**   |
| numpy                 | **1.26.4**   |
| fsspec                | **2023.12.1**|
| scipy                 | **1.10.1**   |
| gensim                | **4.3.2**    |

---

## Business Value

This solution demonstrates how to:

- Improve model performance using synthetic data
- Handle class imbalance effectively
- Build lightweight models suitable for real-time inference
- Provide explainable predictions for stakeholder trust

---

## Tech Stack

- Python
- PyTorch
- Hugging Face Transformers
- Datasets
- SHAP
- Scikit-learn
- Pandas / NumPy
- Matplotlib / Seaborn

---

## Notes

- This repository focuses on the **NLP and modeling pipeline**
- The dashboard/UI layer is not included here and is developed separately
- Large datasets and trained models are not included due to size constraints

---

## Future Improvements

- Deploy ensemble model as an API
- Add real-time inference pipeline
- Experiment with larger LLMs (e.g., LLaMA, GPT-based APIs)
- Optimize inference latency for production use

