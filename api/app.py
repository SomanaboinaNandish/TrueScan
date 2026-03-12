"""
TrueScan — Flask API Backend
Serves the trained Random Forest model for URL threat detection.

Endpoints:
  POST /api/predict        — analyze a URL
  GET  /api/model-info     — model metadata & feature importances
  GET  /api/health         — health check
  GET  /                   — serve frontend
"""

import json
import math
import re
import joblib
import numpy as np
from urllib.parse import urlparse
from flask import Flask, request, jsonify, send_from_directory
from flask import send_file
import os

app = Flask(__name__, static_folder="frontend")

# ── Load model ───────────────────────────────────────────────────────────────
BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH   = os.path.join(BASE, "model", "rf_model.joblib")
FEATURE_PATH = os.path.join(BASE, "model", "feature_names.joblib")
META_PATH    = os.path.join(BASE, "model", "model_metadata.json")

rf_model      = joblib.load(MODEL_PATH)
feature_names = joblib.load(FEATURE_PATH)
with open(META_PATH) as f:
    model_meta = json.load(f)

print(f"✓ Model loaded: {model_meta['model_type']}")
print(f"  Features: {model_meta['n_features']}")
print(f"  Accuracy: {model_meta['accuracy']*100:.2f}%")

# ── Constants ─────────────────────────────────────────────────────────────────
PHISH_TLDS = {"tk","ml","ga","cf","gq","xyz","top","club","online","site",
              "info","biz","click","link","loan","win","download","review",
              "stream","vip","work","party","date","racing","trade","bid",
              "men","accountant","science","faith","buzz","guru","rocks"}

BRAND_NAMES = ["paypal","amazon","google","facebook","apple","microsoft",
               "netflix","instagram","twitter","linkedin","bank","wellsfargo",
               "chase","citibank","bankofamerica","irs","fedex","ups","dhl"]

PHISH_KEYWORDS = ["login","verify","secure","account","update","confirm",
                  "suspended","unlock","alert","billing","invoice","password",
                  "credential","validate","authenticate","reset","recover",
                  "claim","winner","prize","bonus","urgent","important"]

MALICIOUS_PATTERNS = ["cmd=","exec=","eval(","../","shell","base64","rm+",
                       "wget+","curl+","DROP+TABLE","UNION+SELECT","<script"]

SHORTENERS = {"bit.ly","t.co","tinyurl.com","goo.gl","ow.ly","tiny.cc",
              "is.gd","buff.ly","rebrand.ly","lnkd.in","clck.ru"}

# ── Feature extractor (identical to training) ─────────────────────────────────
def entropy(s):
    if not s: return 0.0
    freq = [s.count(c) / len(s) for c in set(s)]
    return -sum(f * math.log2(f) for f in freq if f > 0)

def extract_features(url: str):
    raw = url.strip()
    if not raw.startswith("http"):
        raw = "http://" + raw

    try:
        p = urlparse(raw)
    except Exception:
        return None, {}

    hostname = (p.hostname or "").lower()
    path     = p.path or ""
    query    = p.query or ""
    full     = raw.lower()
    parts    = hostname.split(".")
    tld      = parts[-1] if len(parts) >= 2 else ""
    base     = parts[-2] if len(parts) >= 2 else ""

    f = {}
    f["url_length"]          = len(raw)
    f["domain_length"]       = len(hostname)
    f["path_length"]         = len(path)
    f["num_dots"]            = raw.count(".")
    f["num_hyphens"]         = hostname.count("-")
    f["num_underscores"]     = raw.count("_")
    f["num_slashes"]         = raw.count("/")
    f["num_at"]              = raw.count("@")
    f["num_ampersand"]       = raw.count("&")
    f["num_equals"]          = raw.count("=")
    f["num_percent"]         = raw.count("%")
    f["num_question"]        = raw.count("?")
    f["num_hash"]            = raw.count("#")
    f["num_digits_domain"]   = sum(c.isdigit() for c in hostname)
    f["num_digits_url"]      = sum(c.isdigit() for c in raw)
    f["num_params"]          = len(query.split("&")) if query else 0
    f["subdomain_depth"]     = max(0, len(parts) - 2)
    f["tld_length"]          = len(tld)
    f["is_https"]            = int(p.scheme == "https")
    f["is_ip"]               = int(bool(re.match(r'^\d+\.\d+\.\d+\.\d+$', hostname)))
    f["has_port"]            = int(bool(p.port))
    f["is_suspicious_tld"]   = int(tld in PHISH_TLDS)
    f["is_shortener"]        = int(hostname in SHORTENERS)
    f["has_at_symbol"]       = int("@" in raw)
    f["has_double_slash"]    = int("//" in path)
    f["has_hex_encoding"]    = int(bool(re.search(r'%[0-9a-f]{2}', raw, re.I)))
    f["has_punycode"]        = int("xn--" in hostname)
    f["consecutive_hyphens"] = int("--" in hostname)
    f["brand_in_subdomain"]  = int(any(b in hostname.replace(base+"."+tld,"") for b in BRAND_NAMES))
    f["brand_in_path"]       = int(any(b in path.lower() for b in BRAND_NAMES))
    f["has_phish_keyword"]   = int(any(k in full for k in PHISH_KEYWORDS))
    f["phish_keyword_count"] = sum(1 for k in PHISH_KEYWORDS if k in full)
    f["has_malicious_pat"]   = int(any(m in full for m in MALICIOUS_PATTERNS))
    f["digits_in_domain_ratio"] = f["num_digits_domain"] / max(len(hostname), 1)
    f["domain_entropy"]      = round(entropy(hostname), 6)
    f["path_entropy"]        = round(entropy(path), 6)
    f["url_entropy"]         = round(entropy(raw), 6)
    f["digit_to_letter_ratio"] = f["num_digits_url"] / max(sum(c.isalpha() for c in raw), 1)
    f["special_char_ratio"]  = sum(1 for c in raw if not c.isalnum() and c not in "/:.-_?=&") / max(len(raw), 1)

    return f, {
        "hostname": hostname,
        "tld": tld,
        "base_domain": base,
        "scheme": p.scheme,
        "path": path,
        "query": query,
    }

def build_indicator_messages(f, parsed):
    indicators = []

    def add(level, msg):
        indicators.append({"level": level, "text": msg})

    # Dangerous
    if f.get("is_ip"):
        add("red", "URL uses a raw <b>IP address</b> instead of a domain — common in malware & botnets")
    if f.get("has_malicious_pat"):
        add("red", "Detected <b>malicious patterns</b> (cmd=, exec=, SQL injection, etc.) — possible attack payload")
    if f.get("brand_in_subdomain"):
        add("red", "Brand name found in <b>subdomain</b> while using a different base domain — classic phishing tactic")
    if f.get("has_at_symbol"):
        add("red", "<b>@ symbol</b> in URL — browser ignores everything before it, used in spoofing attacks")
    if f.get("has_punycode"):
        add("red", "<b>Punycode (xn--)</b> in domain — used for homograph attacks to impersonate legitimate sites")
    if f.get("consecutive_hyphens"):
        add("red", "<b>Consecutive hyphens</b> in domain — strong indicator of generated phishing domain")

    # Warnings
    if f.get("is_suspicious_tld"):
        add("yellow", f"TLD <b>.{parsed.get('tld','?')}</b> is frequently abused in phishing and spam campaigns")
    if f.get("phish_keyword_count", 0) >= 2:
        add("yellow", f"<b>{f['phish_keyword_count']} phishing keywords</b> detected in URL path/parameters")
    elif f.get("has_phish_keyword"):
        add("yellow", "Suspicious keyword (login/verify/secure/account) found in URL")
    if f.get("subdomain_depth", 0) >= 3:
        add("yellow", f"<b>{f['subdomain_depth']} subdomain levels</b> — deep chains hide the real domain")
    if f.get("num_hyphens", 0) >= 3:
        add("yellow", f"<b>{f['num_hyphens']} hyphens</b> in domain — legitimately registered domains rarely use many hyphens")
    if f.get("url_length", 0) > 120:
        add("yellow", f"URL length is <b>{f['url_length']} characters</b> — excessively long URLs often hide real destination")
    if not f.get("is_https"):
        add("yellow", "URL uses <b>HTTP</b> (unencrypted) — legitimate services use HTTPS")
    if f.get("has_hex_encoding"):
        add("yellow", "<b>Hex-encoded characters</b> in URL — may obfuscate malicious content from scanners")
    if f.get("num_params", 0) > 5:
        add("yellow", f"<b>{f['num_params']} query parameters</b> — excessive parameters can indicate tracking or injection")
    if f.get("is_shortener"):
        add("yellow", "<b>URL shortener</b> detected — real destination is hidden")
    if f.get("brand_in_path"):
        add("yellow", "Brand name in <b>URL path</b> — may be used to deceive users about the site's identity")

    # Positives
    if f.get("is_https") and not f.get("is_suspicious_tld") and not f.get("brand_in_subdomain"):
        add("green", "<b>HTTPS protocol</b> — connection is encrypted")
    if f.get("subdomain_depth", 0) <= 1 and not f.get("consecutive_hyphens") and not f.get("is_ip"):
        add("green", "<b>Clean domain structure</b> — no suspicious nesting or hyphen patterns")
    if f.get("num_hyphens", 0) == 0:
        add("green", "<b>No hyphens</b> in domain name")
    if f.get("phish_keyword_count", 0) == 0 and not f.get("has_malicious_pat"):
        add("green", "<b>No phishing keywords</b> or malicious patterns detected")

    return indicators


# ── Routes ────────────────────────────────────────────────────────────────────
@app.route("/")
def serve_frontend():
    return send_file(os.path.join(BASE, "frontend", "index.html"))

@app.route("/api/health")
def health():
    return jsonify({
        "status": "ok",
        "model": model_meta["model_type"],
        "accuracy": model_meta["accuracy"],
        "features": model_meta["n_features"],
    })

@app.route("/api/model-info")
def model_info():
    return jsonify({
        "model_type": model_meta["model_type"],
        "accuracy":   model_meta["accuracy"],
        "f1_score":   model_meta["f1_score"],
        "roc_auc":    model_meta["roc_auc"],
        "cv_f1_mean": model_meta["cv_f1_mean"],
        "cv_f1_std":  model_meta["cv_f1_std"],
        "n_features": model_meta["n_features"],
        "train_samples": model_meta["train_samples"],
        "top_features": model_meta["top_features"],
        "feature_importances": dict(list(model_meta["feature_importances"].items())[:15]),
        "confusion_matrix": model_meta["confusion_matrix"],
    })

@app.route("/api/predict", methods=["POST"])
def predict():
    data = request.get_json(force=True)
    url  = (data.get("url") or "").strip()

    if not url:
        return jsonify({"error": "URL is required"}), 400
    if len(url) > 2048:
        return jsonify({"error": "URL too long (max 2048 chars)"}), 400

    # Extract features
    f, parsed = extract_features(url)
    if f is None:
        return jsonify({"error": "Could not parse URL"}), 400

    # Build feature vector in training order
    vec = np.array([[f.get(name, 0) for name in feature_names]], dtype=float)

    # Predict
    pred       = int(rf_model.predict(vec)[0])
    proba      = rf_model.predict_proba(vec)[0]
    confidence = float(max(proba))
    phish_prob = float(proba[1])

    # Determine threat level
    if pred == 1:
        if phish_prob >= 0.85:
            level, title = "danger", "HIGH THREAT"
            description = "Very high probability of malicious content. Do not visit this URL."
        else:
            level, title = "warning", "SUSPICIOUS"
            description = "Multiple threat indicators detected. Proceed with extreme caution."
    else:
        if phish_prob <= 0.15:
            level, title = "safe", "LIKELY SAFE"
            description = "No significant threat indicators detected. URL appears legitimate."
        else:
            level, title = "warning", "POTENTIALLY UNSAFE"
            description = "Some risk factors present. Verify before proceeding."

    # Feature importance for this prediction
    top_features = {}
    importances = rf_model.feature_importances_
    for i, name in enumerate(feature_names):
        top_features[name] = {
            "value": float(vec[0][i]),
            "importance": float(importances[i])
        }

    sorted_imp = sorted(top_features.items(), key=lambda x: x[1]["importance"], reverse=True)

    # Build indicators
    indicators = build_indicator_messages(f, parsed)

    return jsonify({
        "url":          url,
        "prediction":   pred,
        "label":        "phishing" if pred == 1 else "legitimate",
        "level":        level,
        "title":        title,
        "description":  description,
        "threat_score": round(phish_prob * 100, 1),
        "confidence":   round(confidence * 100, 1),
        "phish_prob":   round(phish_prob * 100, 1),
        "legit_prob":   round(proba[0] * 100, 1),
        "features":     f,
        "parsed":       parsed,
        "top_features": dict(sorted_imp[:12]),
        "indicators":   indicators,
        "model":        "RandomForestClassifier (200 estimators)",
    })


if __name__ == "__main__":
    print("\n" + "="*60)
    print("  SENTINEL API  →  http://localhost:5000")
    print("="*60 + "\n")
    app.run(debug=False, host="0.0.0.0", port=5000)
