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

### Prerequisites

- Python 3
- Node.js and npm

From the repository root, install the Python dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate the environment with
`.venv\Scripts\Activate.ps1`.

Install the frontend dependencies:

```bash
cd frontend
npm ci
cd ..
```

### Run the dashboard

Start the Flask API in one terminal from the repository root:

```bash
source .venv/bin/activate
cd backend
python dashboard_backend.py
```

The API runs at http://127.0.0.1:5000. In a second terminal, start the frontend:

```bash
cd frontend
npm run dev
```

Open the local URL printed by Vite. The frontend uses the local API by default;
set `VITE_API_BASE` if the API is hosted at a different address.

The dashboard, prediction endpoint, and training scripts read market data and
news from MongoDB. Configure `MONGODB_URI` in the repository-root `.env` file;
`MONGODB_DATABASE` defaults to `mlops_repe`. Set `FINNHUB_API_KEY` there for
the ingestion job to collect news. Keep `.env` private and do not commit it.

### Run the dashboard with Docker Compose

Generate the local `.env` from the encrypted Ansible Vault before starting the
containers:

```bash
ansible-playbook ansible/playbooks/configure_local.yml --ask-vault-pass
docker compose up --build
```

Open http://localhost:5174 for the dashboard; the API is available at
http://localhost:5000. Compose runs the Flask API and frontend while continuing
to use the configured MongoDB Atlas database; it does not start a MongoDB
container. The API reads local model files and dashboard outputs through bind
mounts, so those artifacts remain outside the images. The default setup keeps
PyTorch and other inference dependencies out of the dashboard API image. The
optional inference image uses CPU-only PyTorch to avoid NVIDIA CUDA libraries.
To enable that prediction service, start Compose with:

```bash
docker compose --profile inference up --build
```

FinBERT's public weights are downloaded on the first prediction and cached in
the `huggingface_cache` Docker volume. The cache survives container recreation
and `docker compose down`; `docker compose down -v` removes it.
The inference worker batches headline encoding and keeps generated embeddings
in memory, so repeated predictions can reuse them until that worker restarts.

Stop the services with `docker compose down`.

### Run the Flask API on Kubernetes

The initial Kubernetes setup deploys the Flask dashboard API with one replica.
Its HPA scales from 1 to 5 replicas when average CPU usage exceeds 70% of the
requested CPU. CPU requests and limits are configured on the Deployment, and
the HPA requires Metrics Server to be installed in the cluster. For Minikube,
enable it with `minikube addons enable metrics-server`; for other local
clusters, install or enable that cluster's Metrics Server.

Build the API image from the repository root:

```bash
docker build -f backend/Dockerfile -t rl-trading-api:dev .
```

Make the image available to your local cluster. Docker Desktop can use its
local image directly. For Minikube or kind, load it with the matching command:

```bash
minikube image load rl-trading-api:dev
# or
kind load docker-image rl-trading-api:dev
```

Build and load the local inference image as well. It includes the default A2C
policy and transformer checkpoint used by the prediction endpoint:

```bash
docker build -f backend/Dockerfile.inference -t rl-trading-inference:dev .
minikube image load rl-trading-inference:dev
# or
kind load docker-image rl-trading-inference:dev
```

Create a Kubernetes Secret from the private `.env` file (which must contain
`MONGODB_URI`), then apply the manifests:

```bash
kubectl create secret generic rl-trading-secrets \
  --namespace default \
  --from-env-file=.env \
  --dry-run=client -o yaml | kubectl apply -f -
kubectl apply -f k8s/
```

Access the API locally and check the rollout and autoscaler:

```bash
kubectl --namespace default port-forward service/rl-trading-api 5000:5000
kubectl --namespace default rollout status deployment/rl-trading-api
kubectl --namespace default get hpa rl-trading-api --watch
```

Deployments use a rolling update with `maxUnavailable: 0`, one extra surge pod,
and readiness probes. For an application update, build and load a uniquely
tagged image, then change the image on the Deployment; wait for the rollout
before considering the update complete:

```bash
docker build -f backend/Dockerfile -t rl-trading-api:dev-v2 .
# Load rl-trading-api:dev-v2 into Minikube or kind if applicable.
kubectl --namespace default set image deployment/rl-trading-api \
  api=rl-trading-api:dev-v2
kubectl --namespace default rollout status deployment/rl-trading-api
```

The API is the first HPA target because it is part of the default Compose
stack. It forwards predictions to a separate inference Deployment; apply the
included inference manifest after building and loading its image.

### Monitor the Kubernetes app with Prometheus and Grafana

The Flask API and optional inference service expose Prometheus metrics at
`/metrics`. The API metrics include request volume, status, and latency;
MongoDB operation latency and errors; ingestion freshness and last-run counts;
and policy/transformer cache activity and load duration. Prometheus labels use
Flask route templates rather than ticker symbols or request IDs. The scrape
endpoint refreshes ingestion-run metrics from MongoDB at most once per minute.

For Kubernetes, use the Prometheus Community `kube-prometheus-stack` Helm
chart. It installs Prometheus, Grafana, Alertmanager, kube-state-metrics, and
node-exporter. The included ServiceMonitors scrape the API, and the Grafana
dashboard and Prometheus alert rules are provisioned from `k8s/monitoring/`.
The optional inference ServiceMonitor starts scraping when an inference
Service with the expected label and `http` port is deployed.

Create a namespace and a private Grafana admin Secret. Replace the example
password before running the command; do not commit the Secret:

```bash
kubectl create namespace monitoring \
  --dry-run=client -o yaml | kubectl apply -f -
kubectl create secret generic grafana-admin \
  --namespace monitoring \
  --from-literal=admin-user=admin \
  --from-literal=admin-password='<replace-with-a-private-password>' \
  --dry-run=client -o yaml | kubectl apply -f -
```

For the local Grafana login, retrieve the password from the Secret:

```bash
kubectl get secret grafana-admin --namespace monitoring \
  -o jsonpath='{.data.admin-password}' | base64 --decode
echo
```

Install the chart, then apply the application monitoring resources:

```bash
helm repo add prometheus-community \
  https://prometheus-community.github.io/helm-charts
helm repo update
helm upgrade --install monitoring \
  prometheus-community/kube-prometheus-stack \
  --namespace monitoring \
  --create-namespace \
  --values k8s/monitoring/values.yaml
kubectl apply \
  -f k8s/monitoring/api-servicemonitor.yaml \
  -f k8s/monitoring/alerts.yaml \
  -f k8s/monitoring/dashboard.yaml
```

With the API port-forward running from the previous section, verify its
exporter directly at http://localhost:5000/metrics.

The chart's kube-state-metrics and node-exporter provide Kubernetes workload,
pod, node, and HPA visibility; the existing Metrics Server is still needed for
the CPU-based HPA itself. Access Grafana and Prometheus with port forwarding:

```bash
kubectl --namespace monitoring port-forward service/monitoring-grafana 3001:80
kubectl --namespace monitoring port-forward \
  service/monitoring-kube-prometheus-prometheus 9091:9090
```

Open Grafana at http://localhost:3001 and sign in with the Secret credentials.
Prometheus targets can be checked at http://localhost:9091/targets. The alert
rules are evaluated by Prometheus; configure an Alertmanager receiver later if
you want notifications sent to email or chat.

### Train the models

Before training, populate MongoDB with enough historical data. From the
repository root, run an initial backfill (the example covers 450 calendar days):

```bash
python ingestion/collect_market_data.py --profile bootstrap \
  --lookback-days 450 --news-days 365
```

Run the collector nightly to keep the shared dataset current:

```bash
python ingestion/collect_market_data.py --profile nightly
```

The dashboard API exposes `/api/ingestion/status` for the latest collector run.

### Nightly ingestion with GitHub Actions

The workflow at `.github/workflows/nightly-ingestion.yml` runs ingestion daily
at 02:30 UTC and can also be started manually from the repository's **Actions** tab.
Commit it to the default branch and make sure GitHub Actions is enabled for the
repository; scheduled workflows run from the default branch.
Before enabling it, add these values under **Settings → Secrets and variables → Actions**:

- Repository secret `MONGODB_URI`
- Repository secret `FINNHUB_API_KEY`
- Repository variable `MONGODB_DATABASE` (optional; defaults to `mlops_repe`)

### Push tests and email updates

The workflow at `.github/workflows/push-tests-email.yml` runs the ingestion and
backend tests on every push. If both pass, it builds and pushes the API,
frontend, and inference images for `linux/amd64` and `linux/arm64`. It then
emails the test and image-publish outcomes with a link to the run. Manual
workflow dispatch runs the tests and sends an email but does not publish images.

Add these under **Settings → Secrets and variables → Actions**:

- Repository variable `SMTP_HOST` and optionally `SMTP_PORT` (defaults to `587`)
- Repository secrets `SMTP_USERNAME`, `SMTP_PASSWORD`, and `SMTP_TO`
- Optional repository secret `SMTP_FROM` (defaults to `SMTP_USERNAME`)
- Repository secrets `DOCKERHUB_USERNAME` and `DOCKERHUB_PASSWORD` (a Docker Hub
  access token is recommended for the password)

Create these Docker Hub repositories under `DOCKERHUB_USERNAME`:
`rl-based-trading-agent-api`, `rl-based-trading-agent-frontend`, and
`rl-based-trading-agent-inference`. Every push publishes a `sha-<short-sha>` tag;
the default branch also updates `latest`.

Set `SMTP_TO` to the intended recipient and use your mail provider's SMTP host
and an app password or SMTP-specific credential for `SMTP_PASSWORD`. Keep the
`.env` file and SMTP credentials out of GitHub source control.

For MongoDB Atlas, configure network access for the runner. GitHub-hosted runner
IP addresses change, so use a self-hosted runner with stable egress or another
restricted network option rather than leaving broad access enabled.

### Ansible roles and Vault

Ansible can run locally on macOS; no Ubuntu VM is required for this setup.
Install Ansible in the active Python environment:

```bash
python -m pip install -r ansible/requirements.txt
ansible localhost -i ansible/inventory/local.yml -c local -m ansible.builtin.ping
```

Create the encrypted secrets file:

```bash
ansible-vault create ansible/group_vars/all/vault.yml
```

In the editor, add the keys shown in
`ansible/group_vars/all/vault.yml.example` and copy your secret values locally.
Choose a strong Vault password and keep it outside the repository. The encrypted
Vault file can be committed; never commit a plaintext secrets file or the Vault
password.

Run the playbook from the repository root:

```bash
ansible-playbook ansible/playbooks/configure_local.yml --ask-vault-pass
```

The `validate_vault` role checks that the secrets file exists, is encrypted, and
contains the required variables. The `app_environment` role renders the
repository-root `.env` with file permissions restricted to the current user.
Running the playbook replaces the existing `.env`, so first make sure the Vault
contains the correct values. The push workflow also syntax-checks the playbook;
it does not need or access the Vault secrets.

Training commands run from `backend/` and use MongoDB rather than fetching
market data from the providers. Activate the virtual environment first, then
run the desired experiment:

```bash
cd backend
python Baseline_yfinance.py
python BERT_yfinance.py
python MultimodalTransformer.py
```

For BERT and multimodal training, pass `--refresh-data` to rebuild an existing
cached dataset from the latest MongoDB data; without it, those scripts reuse
their saved dataset for repeatable runs.

Training can take a long time and may download FinBERT model files. Generated
models and output data are saved under `backend/models/` and `backend/outputs/`.

### MLflow experiment tracking

Existing runs are imported from the saved summaries and model files; this does not
retrain them. Run once from `backend/`:

```bash
python track_existing_experiments.py
```

New training runs are automatically logged to the `baseline`, `finbert`, and
`multimodal` MLflow experiments, including parameters, validation metrics, and
model artifacts. Start the local MLflow UI from `backend/`:

```bash
python -m mlflow server --backend-store-uri sqlite:///mlflow.db \
  --host 127.0.0.1 --port 5001
```

Open http://127.0.0.1:5001 to compare runs. The local tracking store is
`backend/mlflow.db` with artifacts in `backend/mlruns`; set
`MLFLOW_TRACKING_URI` to use a remote MLflow server.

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
