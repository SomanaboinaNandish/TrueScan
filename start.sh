#!/bin/bash
# SENTINEL — Quick Start Script

echo ""
echo "╔══════════════════════════════════════════════════════╗"
echo "║       SENTINEL — URL Threat Intelligence Engine       ║"
echo "╚══════════════════════════════════════════════════════╝"
echo ""

# Step 1: Install dependencies
echo "[1/3] Installing dependencies..."
pip install flask scikit-learn numpy pandas joblib -q

# Step 2: Generate dataset + train model (only if model doesn't exist)
if [ ! -f "model/rf_model.joblib" ]; then
  echo "[2/3] Generating dataset and training Random Forest model..."
  python3 model/generate_dataset.py
  python3 model/train_model.py
else
  echo "[2/3] Model already trained — skipping."
fi

# Step 3: Copy model into API folder
cp model/rf_model.joblib api/model/ 2>/dev/null
cp model/feature_names.joblib api/model/ 2>/dev/null
cp model/model_metadata.json api/model/ 2>/dev/null

# Step 4: Start Flask API
echo "[3/3] Starting Flask API server..."
echo ""
echo "  → Open browser: http://localhost:5000"
echo "  → API endpoint: http://localhost:5000/api/predict"
echo "  → Model info:   http://localhost:5000/api/model-info"
echo ""
cd api && python3 app.py
