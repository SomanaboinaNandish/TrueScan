# 🛡️ SENTINEL — ML-Powered URL Threat Intelligence

Real-time phishing & malicious URL detection using a trained **Random Forest** classifier with 39 URL features.

---

## 📁 Project Structure

```
sentinel/
├── model/
│   ├── generate_dataset.py     # Synthetic dataset generator (16,000 URLs)
│   ├── train_model.py          # Model training pipeline
│   ├── rf_model.joblib         # Trained Random Forest model
│   ├── feature_names.joblib    # Feature ordering
│   ├── model_metadata.json     # Accuracy, importances, confusion matrix
│   └── url_dataset.csv         # Training data
│
├── api/
│   ├── app.py                  # Flask REST API
│   ├── model/                  # Model files (copied from /model)
│   └── frontend/
│       └── index.html          # Web UI (served by Flask)
│
├── requirements.txt
├── start.sh                    # One-click startup
└── README.md
```

---

## 🚀 Quick Start

```bash
cd sentinel
bash start.sh
# Open: http://localhost:5000
```

Or manually:

```bash
pip install flask scikit-learn numpy pandas joblib

# Step 1: Generate dataset
python3 model/generate_dataset.py

# Step 2: Train model
python3 model/train_model.py

# Step 3: Copy model to API
cp model/*.joblib api/model/
cp model/model_metadata.json api/model/

# Step 4: Start API
cd api && python3 app.py
```

---

## 🤖 The ML Model

### Algorithm: `RandomForestClassifier`
| Parameter         | Value          |
|-------------------|----------------|
| `n_estimators`    | 200 trees      |
| `max_features`    | sqrt           |
| `class_weight`    | balanced       |
| `min_samples_leaf`| 2              |

### Performance
| Metric     | Score   |
|------------|---------|
| Accuracy   | ~99%+   |
| F1 Score   | ~99%+   |
| ROC-AUC    | ~99%+   |
| CV F1 (5-fold) | ~99%+ |

### 39 Features Extracted Per URL

**Structural / Count:**
- `url_length`, `domain_length`, `path_length`
- `num_dots`, `num_hyphens`, `num_underscores`, `num_slashes`
- `num_at`, `num_ampersand`, `num_equals`, `num_percent`
- `num_question`, `num_hash`, `num_params`
- `num_digits_domain`, `num_digits_url`
- `subdomain_depth`, `tld_length`

**Boolean Flags:**
- `is_https`, `is_ip`, `has_port`
- `is_suspicious_tld`, `is_shortener`
- `has_at_symbol`, `has_double_slash`, `has_hex_encoding`
- `has_punycode`, `consecutive_hyphens`
- `brand_in_subdomain`, `brand_in_path`
- `has_phish_keyword`, `has_malicious_pat`

**Statistical:**
- `domain_entropy`, `path_entropy`, `url_entropy`
- `digits_in_domain_ratio`, `digit_to_letter_ratio`
- `special_char_ratio`, `phish_keyword_count`

---

## 🔌 API Reference

### `POST /api/predict`
```json
// Request
{ "url": "http://paypal-verify.tk/login?token=abc" }

// Response
{
  "url": "http://paypal-verify.tk/login?token=abc",
  "prediction": 1,
  "label": "phishing",
  "level": "danger",
  "title": "HIGH THREAT",
  "description": "Very high probability of malicious content.",
  "threat_score": 97.3,
  "confidence": 97.3,
  "phish_prob": 97.3,
  "legit_prob": 2.7,
  "features": { ... },
  "indicators": [ { "level": "red", "text": "..." }, ... ],
  "top_features": { ... },
  "model": "RandomForestClassifier (200 estimators)"
}
```

### `GET /api/model-info`
Returns accuracy, F1, ROC-AUC, confusion matrix, feature importances.

### `GET /api/health`
Health check + model status.

---

## 📊 Dataset

- **16,000 URLs total** — 8,000 legitimate + 8,000 phishing
- Generated using real-world phishing patterns from PhiUSIIL & ISCX-URL literature
- Phishing strategies: brand impersonation, IP-based, typosquatting, deep subdomains,
  malicious payloads, URL shorteners, suspicious TLDs, digit substitution

### To use a real dataset instead:
1. Download [PhiUSIIL](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset) or [ISCX-URL2016](https://www.unb.ca/cic/datasets/url-2016.html)
2. Replace `url_dataset.csv` with the real dataset
3. Re-run `python3 model/train_model.py`

---

## 🔧 Extending the Model

To try **XGBoost** (install separately):
```python
from xgboost import XGBClassifier
model = XGBClassifier(n_estimators=300, max_depth=8, learning_rate=0.05)
```

To add **WHOIS / DNS features** (for even better accuracy):
- Domain registration age
- ASN / IP geolocation
- DNS record counts (MX, A, NS)
