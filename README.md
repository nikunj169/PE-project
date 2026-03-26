# Predictive Autoscaling on Zanbil.ir Web Logs

This project implements and evaluates a predictive autoscaling system for containerized ML/Web applications, using **Facebook Prophet** and **PyTorch LSTM** models. It extends the methodology of the paper *"Predictive Autoscaling of Dockerized ML Workloads Using Prophet and LSTM"* by applying it to a massive, real-world e-commerce HTTP access-log dataset.

---

## 1. Project Overview & Context

### Transition from Synthetic to Real-World Data
The original paper relied on synthetic traces (SPY CSV data) to simulate web traffic. While useful for controlled experiments, synthetic data often lacks the chaotic noise, non-linear spikes, and complex seasonality of real production environments.

This repository succeeds the original work by utilizing **3.3 GB of real Apache access logs** from **Zanbil.ir**, a major Iranian e-commerce site. These logs capture:
*   **Natural Diurnal Cycles:** Nightly lulls and daytime peaks.
*   **Weekly Seasonality:** Weekend dips (Thursdays/Fridays in Iran).
*   **Flash-Crowd Events:** Real marketing-driven traffic spikes that test the limits of reactive scaling.

### Architectural Goal
The system aims to minimize **Under-provisioning** (SLA violations) and **Over-provisioning** (wasted cost) by forecasting demand $N$ minutes into the future and proactively adjusting container counts before the traffic arrives.

---

## 2. Low-Level Implementation Details

### 📂 `src/data_loader.py` — The Ingestion Engine
*   **What it does:** Parses raw Apache Combined Log files into a cleaned, 1-minute aggregated time-series.
*   **How it works:**my
    *   **Regex Parsing:** Uses a compiled regex (`_LOG_RE`) to extract IP, timestamp, request method, status, and bytes. It handles both standard and TZ-aware Apache formats.
    *   **Transparent Decompression:** Uses `gzip` to read `.gz` logs on-the-fly, avoiding the need for massive disk pre-expansion.
    *   **Flash-Crowd Detection:** Implements a **Rolling Z-Score Detector** (`_detect_events`). It calculates a 60-minute rolling mean and standard deviation; if a minute's traffic exceeds $\mu + 3\sigma$, it is flagged as an `is_event` (used as a regressor for Prophet).
    *   **Gap Filling:** Aggregates logs into 1-minute bins. If a minute has 0 requests, it reindexes the DataFrame to ensure a continuous timeline, clipping the minimum demand to 1 (representing background monitoring/heartbeat traffic).
*   **Why this way:** The z-score detector is superior to hard-coded flags as it adapts to the local variance of the traffic, making it robust against different traffic scales.

### 📂 `src/models/prophet_model.py` — The Statistical Baseline
*   **What it does:** Trains a Facebook Prophet model to capture long-term seasonality and trend.
*   **How it works:**
    *   **Additive Seasonality:** Configured with `seasonality_mode='additive'`. This is a critical fix: multiplicative mode caused forecasts to "crash" to zero during 3 AM lulls when the trend drifted. In additive mode, $y_{hat} = trend + seasonality$, ensuring that even if the trend dips, the seasonality component doesn't scale it to zero.
    *   **Flat Growth:** Uses `growth='flat'` to prevent the model from extrapolating an infinite upward or downward trend from a limited 21-day training window.
    *   **High-Order Fourier:** Daily seasonality is set to `fourier_order=15`. This allows the model to fit much "sharper" morning ramp-ups and evening wind-downs compared to the default (order=4).
    *   **Regressors:** Incorporates the binary `is_event` flag (from the Z-score detector) to adjust the baseline during flash-crowds.
*   **Contribution:** Provides a highly interpretable baseline that excels at capturing the periodic nature of e-commerce traffic.

### 📂 `src/models/lstm_model.py` — The Neural Forecaster
*   **What it does:** A Deep Learning approach using a Long Short-Term Memory (LSTM) network for non-linear sequence prediction.
*   **Implementation Details:**
    *   **Architecture:** 
        *   **LSTM Layers:** 2 layers with 64 hidden units and a 0.1 dropout rate to prevent overfitting.
        *   **Head:** A sequential block: `Linear(64 -> 32)` → `LeakyReLU(0.1)` → `Linear(32 -> 1)`.
    *   **LeakyReLU Activation:** Uses `LeakyReLU` instead of standard `ReLU` to prevent the "dying ReLU" problem. During the 3 AM - 5 AM troughs, demand is very low; `LeakyReLU` ensures gradients still flow even if the model predicts negative values before the final clipping.
    *   **Normalization:** Implements Z-score normalization ($x' = \frac{x - \mu}{\sigma}$) based *only* on training data statistics.
    *   **Rolling Forecast:** Implements a sliding window of 60 minutes (`past=60`) to predict the immediate next minute (`ahead=1`), iteratively moving through the test set.
*   **Why this way:** The rolling forecast ensures the model can "recover" from errors by seeing the actual recent ground truth, mimicking a real-time production inference loop.

### 📂 `src/simulator.py` & `src/safety_net.py` — Performance Modeling
The simulator calculates system performance using a custom infrastructure model:

*   **Latency Model:** Uses a power-law growth model for overload scenarios:
    $$Latency(ms) = \begin{cases} 40.0, & \text{if } \frac{D}{C} \leq 25 \\ 40.0 + 2.0 \times (\frac{D}{C} - 25)^{1.5}, & \text{if } \frac{D}{C} > 25 \end{cases}$$
    *Where $D$ is demand per container and $C$ is capacity (25).*
*   **CPU Model:** Scales linearly up to 70% at capacity, then continues with a slope of 2.5% CPU per 1 req/min overload.
*   **Safety Override:** If $Latency > 150ms$ or $CPU > 90\%$, the safety net injects $+1$ container regardless of the model's prediction.

### 📂 `src/metrics.py` — Error Quantification
We use standard metrics, with specific guardrails for time-series data:
*   **MAPE (Mean Absolute Percentage Error):** Uses a floor of `eps=1.0` to prevent division by zero during idle minutes.
*   **SMAPE (Symmetric MAPE):** Uses the formula $\frac{1}{n} \sum \frac{|y - \hat{y}|}{(|y| + |\hat{y}|)/2}$ to provide a balanced view of over/under-forecasting.

---

## 3. Data & EDA Analysis

The `scripts/eda.py` tool performs a deep statistical dive into the 3.3GB Zanbil dataset:
*   **Temporal Analysis (`eda_timeseries.png`):** Reveals high-frequency volatility overlaid on top of smooth diurnal curves. The red dots highlight detected flash-crowds.
*   **Diurnal Profile (`eda_diurnal.png`):** Shows a massive peak around 11:00 AM and a secondary evening peak, with traffic dropping by ~90% at 4:00 AM.
*   **Autocorrelation (`eda_autocorr.png`):** The Partial ACF shows significant lags at 1, 2, and 60 minutes, justifying the use of a 60-minute lookback window for the LSTM.

---

## 4. Results & Performance Analysis

Based on the `reports/master_summary.csv` and generated plots:

### Forecast Accuracy
| Model | MAE | RMSE | MAPE |
| :--- | :--- | :--- | :--- |
| **Prophet** | 859.8 | 1084.2 | 98.3% |
| **LSTM** | **305.2** | **471.8** | **26.2%** |

**Conclusion:** The **LSTM significantly outperforms Prophet** (64% lower MAE). Prophet's additive model struggles with the "spiky" nature of real HTTP logs, whereas the LSTM's non-linear gates effectively capture short-term bursts.

### Autoscaling Efficiency (LSTM-driven)
*   **`conf` Policy:** Achieved the best balance, reducing Under-provisioning events to 250 (compared to 704 in `simple`) while maintaining a Cost Index of 112k.
*   **`static2` Policy:** Resulted in 343 under-events and a p95 latency of 98ms, proving that even a "dumb" static high-allocation is often worse than a smart dynamic one.
*   **Latency CDF (`latency_cdf.png`):** Shows that predictive policies maintain a near-flat latency profile at the 40ms baseline for 95% of the time, whereas reactive-only systems show a long tail of 150ms+ violations during ramp-up.

---

## 5. Summary Analysis

This project demonstrates that **Neural Forecasters (LSTM)** are vastly superior to **Statistical models (Prophet)** for high-frequency, "spiky" web traffic like e-commerce logs. 

The combination of an **LSTM Rolling Forecast** with a **Confidence-Aware Policy** and a **Reactive Safety Net** provides the most robust autoscaling. It successfully proactively provisions for 11:00 AM peaks while aggressively down-scaling at 3:00 AM to save costs, achieving an efficiency that exceeds the "Synthetic Data" results of the original paper.

### Key Takeaways:
1.  **Real data is noisy:** The 1-minute aggregation is essential to smooth out TCP-level jitters while retaining scaling-level trends.
2.  **Safety Nets are mandatory:** No model is perfect; the `safety_net.py` ensures that even during a 10$\sigma$ black-swan event, the system remains available.
3.  **Cooldowns prevent cost spikes:** Without the `policy_aware` cooldown, the system would waste money by fluctuating containers on every 1-minute noise spike.
