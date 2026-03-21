# Big Data Analytics Framework for Multi-Asset Cryptocurrency Portfolio Management

![Python](https://img.shields.io/badge/Python-3.10-blue)
![Deep Learning](https://img.shields.io/badge/DeepLearning-LSTM-red)
![Streaming](https://img.shields.io/badge/System-Streaming-green)
![Big Data](https://img.shields.io/badge/BigData-Analytics-orange)
![License](https://img.shields.io/badge/License-Academic-lightgrey)

---

# Project Overview

This project implements a **scalable Big Data Analytics framework** for **multi-asset cryptocurrency portfolio management**, integrating deep learning, real-time streaming, and intelligent decision-making systems.

The objective is to:

- Detect anomalies in cryptocurrency market data  
- Model temporal dependencies using LSTM  
- Enable real-time analytics through streaming pipelines  
- Support automated decision-making using agent systems  

The framework combines **batch processing and streaming pipelines** to ensure robust and scalable analysis.

---

# System Components

The framework consists of four major components:

### Data Pipeline

- Data ingestion from sources (APIs, datasets)
- Preprocessing and transformation
- Feature engineering for time-series modeling

### LSTM Model

- Time-series learning
- Sequential pattern extraction
- Anomaly detection

### Streaming Engine

- Real-time data processing
- Continuous inference
- Event-driven architecture

### Agent System

- Decision-making based on model predictions
- Logging and reporting
- Automated response generation

---

# Project Pipeline

```
Crypto Market Data
        │
        ▼
Data Ingestion (Batch + Streaming)
        │
        ▼
Data Preprocessing & Feature Engineering
        │
        ▼
LSTM Model Training
        │
        ▼
Real-Time Streaming Inference
        │
        ▼
Anomaly Detection
        │
        ▼
Agent Decision System
        │
        ▼
Logging & Monitoring
```

---

# Dataset

The dataset consists of **cryptocurrency market data** obtained from:

- Binance API  
- Kaggle datasets  

Dataset sources:

Binance Historical Data  
https://www.binance.com/en/landing/data  

Kaggle  
https://www.kaggle.com/datasets  

---

# Features Used

The model utilizes time-series features such as:

| Feature | Description |
|------|-------------|
| Price | Asset price |
| Volume | Trading volume |
| Returns | Log returns |
| Moving Averages | Trend indicators |
| Volatility | Price variation |
| Technical Indicators | Derived signals |

---

# Evaluation Metrics

Model performance is evaluated using:

| Metric | Description |
|------|-------------|
| MAE | Mean Absolute Error |
| RMSE | Root Mean Squared Error |
| Accuracy | Prediction correctness |
| F1 Score | Precision-recall balance |

---

# Key Functionalities

- Real-time anomaly detection  
- Streaming data processing  
- LSTM-based time-series modeling  
- Agent-based decision system  
- Modular and scalable architecture  

---

# Technologies Used

### Programming Language

Python

### Libraries

- pandas  
- numpy  
- scikit-learn  
- TensorFlow / Keras  
- matplotlib  
- seaborn  

---

# Installation

Clone the repository

```bash
git clone https://github.com/RishiRaajhaA/crypto-portfolio-anomaly-detection-framework.git
cd crypto-portfolio-anomaly-detection-framework
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

# Usage

Run the streaming pipeline:

```bash
python scripts/run_streaming.py
```

---

# Project Structure

```
crypto-portfolio-anomaly-detection-framework/
│
├── logs/
│   ├── fit/
│   ├── agent_decisions.log
│   └── agent_report.json
│
├── notebooks/
│   ├── lstm_training.ipynb
│   └── model_evaluation.ipynb
│
├── scripts/
│   ├── run_streaming.py
│   └── test_ws.py
│
├── src/
│   ├── agent.py
│   ├── batch_processor.py
│   ├── config.py
│   ├── data_pipeline.py
│   ├── model.py
│   ├── streaming.py
│   ├── tfrecord_utils.py
│   ├── train_model.py
│
├── requirements.txt
```

---

# Key Insights

- LSTM models effectively capture **temporal patterns in crypto markets**  
- Streaming pipelines enable **real-time anomaly detection**  
- Agent systems allow **automated decision-making**  
- Combining batch and streaming improves **system robustness**  

---

# Future Work

- Kafka-based streaming integration  
- Real-time dashboard (Streamlit)  
- Model optimization  
- Cloud deployment (AWS/GCP)  

---

# Authors

Rishi Raajha A  
Naveen Sankar RS  
Sakthi Pranav S  
Harshvardhan V  

Amrita School of Artificial Intelligence  
Amrita Vishwa Vidyapeetham  

---

# License

This project is intended for **academic and research purposes**.
