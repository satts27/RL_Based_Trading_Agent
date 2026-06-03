# Multimodal Reinforcement Learning for Automated Stock Trading

> Integrating financial news sentiment and market dynamics via transformer-based deep RL for automated portfolio management.

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange)](https://pytorch.org/)
[![stable-baselines3](https://img.shields.io/badge/stable--baselines3-latest-green)](https://stable-baselines3.readthedocs.io/)

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

---

## 📄 Abstract

Reinforcement learning (RL) has emerged as a promising approach for automated stock trading, but existing methods often rely on simplified state representations that fail to capture temporal dependencies and multimodal market signals. This project proposes two enhanced deep RL frameworks that extend the ensemble strategy of Yang et al. (2020):

1. **FinBERT-Augmented RL** — integrates financial news sentiment scores into the state representation as lightweight scalar features.
2. **Multimodal Transformer RL** — learns joint representations from historical price sequences and news headlines through cross-attention mechanisms.

Both frameworks are evaluated on major US technology stocks and outperform the baseline ensemble method, with the multimodal transformer achieving the highest Sharpe ratio and cumulative return.

---

## 🏗️ Architecture Overview

### Approach 1: FinBERT Sentiment-Augmented Ensemble RL

Financial news headlines are processed by FinBERT to extract daily scalar sentiment scores, which are appended to the standard market state observation. The augmented state is fed into an ensemble of PPO, A2C, and DDPG agents.

```
State = [Balance, Prices, Holdings, MACD, RSI, CCI, ADX, Sentiment Scores (FinBERT)]
```

### Approach 2: Multimodal Transformer-Based Ensemble RL

A cross-modal transformer fuses:

- **Price Encoder** — 30-day window of OHLCV data + technical indicators
- **News Encoder** — FinBERT [CLS] embeddings of daily headlines
- **Cross-Attention Fusion** — price queries attend over news keys/values

The resulting multimodal embedding replaces the raw state observation for RL policy learning.

```
State = [Balance, Holdings, Multimodal Embedding (Transformer)]
```

---

## 📊 Results

### Final 30-Day Holdout Performance

| Method            | Return (%) | Volatility (%) | Sharpe Ratio |
| ----------------- | ---------- | -------------- | ------------ |
| Baseline RL       | 2.6        | 7.6            | 2.97         |
| DJIA Benchmark    | 9.8        | 14.7           | 5.61         |
| FinBERT RL        | 12.2       | 18.6           | 5.48         |
| **Multimodal RL** | **17.8**   | **25.1**       | **5.78**     |

### Equity Curve (Final 30-Day Holdout)

![Equity Curve](results/holdout_equity_curve.png)

### Drawdown Curve

![Drawdown Curve](results/holdout_drawdown_curve.png)

### Return Comparison

![Return Comparison](results/holdout_return_comparison.png)

### Sharpe Ratio Comparison

![Sharpe Comparison](results/holdout_sharpe_comparison.png)

### Volatility Comparison

![Volatility Comparison](results/holdout_volatility_comparison.png)

---

## 🔧 Installation

```bash
git clone https://github.com/your-username/multimodal-rl-trading.git
cd multimodal-rl-trading
pip install -r requirements.txt
```

### Requirements

```
torch>=2.0
stable-baselines3
gymnasium
yfinance
transformers
finnhub-python
pandas
numpy
ta
```

---

## 🚀 Usage

### 1. Data Collection

```bash
# Fetch market data and news headlines
python data/fetch_market_data.py --tickers AAPL MSFT GOOGL AMZN META --start 2020-01-01 --end 2024-01-01
python data/fetch_news.py --tickers AAPL MSFT GOOGL AMZN META
```

### 2. Train FinBERT-Augmented RL

```bash
python train.py --mode finbert --tickers AAPL MSFT GOOGL AMZN META
```

### 3. Train Multimodal Transformer RL

```bash
# Pre-train the multimodal transformer
python pretrain_transformer.py --window 30

# Train the RL agents with multimodal state
python train.py --mode multimodal --tickers AAPL MSFT GOOGL AMZN META
```

### 4. Evaluate on Holdout Period

```bash
python evaluate.py --mode multimodal --holdout_days 30
```

## 🧠 Methodology

### Problem Formulation (POMDP)

Trading is formulated as a **Partially Observable Markov Decision Process (POMDP)**:

- **State Space**: True market state (unobservable)
- **Observation Space**: Price features, technical indicators, sentiment/embeddings
- **Action Space**: Continuous portfolio weights `a ∈ [−1, 1]^d`
- **Reward**: Change in portfolio value (with transaction cost penalty for multimodal)

### Ensemble Strategy

Three independent RL agents (PPO, A2C, DDPG) are trained on rolling windows. The ensemble action is the average of all agent outputs:

```
a_t = (1/K) * Σ a_t^(k)
```

The best-performing policy (by Sharpe ratio on validation) is selected for deployment each window.

### FinBERT Sentiment Extraction

For each stock on each trading day, headlines from the 24-hour pre-market window are scored by FinBERT and aggregated:

```
s_k = +c_k (positive) | 0 (neutral) | -c_k (negative)
n_t^(i) = mean(s_k for all articles k on day t)
```

### Cross-Modal Attention

Price sequence embeddings act as queries; news embeddings serve as keys and values:

```
H_fused = MultiHeadAttention(H_price, H_news, H_news)
```

## 👥 Authors

| Name                            | Institute      |
| ------------------------------- | -------------- |
| Abhay Aggarwal (MT2025701)      | IIIT Bangalore |
| Akshat Kumar Tiwari (MT2025704) | IIIT Bangalore |
| Saikat Pal (MT2025723)          | IIIT Bangalore |
| Surya Ganiga (MT2025728)        | IIIT Bangalore |
