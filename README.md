# ⚡ ML Model Arena — Hospital Readmission Prediction Dashboard

A premium, interactive **Streamlit** dashboard that compares **6 machine learning classification models** trained on a hospital readmission dataset (30,000 patients). The dashboard ranks all models using a composite scoring formula and provides detailed analysis explaining why each model earned its position.

---

## 📸 Features

| Feature | Description |
|---------|-------------|
| 🏠 **Dashboard** | Trophy banner for the winner, medal-ranked cards for all 6 models, composite score bar chart, and top-3 radar chart |
| 🏆 **Rankings** | Ordered list of all models with metric pills, descriptions, and a **"Why Rank #X"** reasoning box for each |
| 🔬 **Deep Dive** | Select any model for per-class bar charts, radar profile, strengths/weaknesses, and ranking justification |
| 📊 **Compare** | Side-by-side metric bar charts, full 6-model radar overlay, and a performance heatmap |

---

## 🧠 Models Analyzed

| Rank | Model | Accuracy | Macro F1 | Minority Recall | Author |
|------|-------|----------|----------|-----------------|--------|
| 🥇 | **K-Nearest Neighbors** | 60.1% | 0.46 | 0.36 | Yashash |
| 🥈 | Gradient Boosting | 66.4% | 0.48 | 0.27 | Jagath |
| 🥉 | XGBoost | 70.2% | 0.49 | 0.22 | Jagath |
| 4️⃣ | CatBoost | 51.6% | 0.42 | 0.45 | Yashash |
| 5️⃣ | Random Forest | 61.8% | 0.46 | 0.30 | Koushik |
| 6️⃣ | Decision Tree | 86.9% | 0.47 | 0.00 | Koushik |

### Composite Score Formula

```
Composite = 25% × Accuracy + 30% × Macro F1 + 25% × Minority Recall + 20% × Minority F1
```

> **Why not just accuracy?** The dataset is heavily imbalanced (87% No / 13% Yes).
> Decision Tree gets 86.9% accuracy by predicting "No" for every patient — but catches
> zero readmissions. The composite score rewards models that actually detect the minority class.

---

## 📂 Project Structure

```
machine-learning proj/
├── app.py                          # Streamlit dashboard (main application)
├── requirements.txt                # Python dependencies
├── README.md                       # This file
├── jagath_simulated_work.ipynb     # XGBoost & Gradient Boosting analysis
├── koushik_simulated_work.ipynb    # Decision Tree & Random Forest analysis
└── yashash_simulated_work.ipynb    # KNN & CatBoost analysis
```

---

## 📋 Dataset

| Property | Value |
|----------|-------|
| **Name** | Hospital Readmissions 30K |
| **Samples** | 30,000 patients |
| **Features** | 11 (age, gender, blood pressure, cholesterol, BMI, diabetes, hypertension, medication count, length of stay, discharge destination) |
| **Target** | `readmitted_30_days` (Yes / No) |
| **Class Distribution** | ~87% No / ~13% Yes (imbalanced) |
| **Preprocessing** | Blood pressure split into systolic/diastolic, label encoding, SMOTE oversampling (applied in most models) |

---

## 🚀 Run Locally

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Installation

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/ml-model-arena.git
cd ml-model-arena

# Install dependencies
pip install -r requirements.txt

# Run the dashboard
streamlit run app.py
```

The app will open at **http://localhost:8501**

---

## ☁️ Deployment

### Streamlit Community Cloud (Free — Recommended)

1. Push this repo to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Sign in with GitHub → Click **"New app"**
4. Select your repo, branch `main`, and file `app.py`
5. Click **Deploy** — live in ~2 minutes!

### Render (Free tier)

1. Push to GitHub
2. Go to [render.com](https://render.com) → **New Web Service**
3. Connect repo and set:
   - **Build:** `pip install -r requirements.txt`
   - **Start:** `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`

---

## 🛠 Tech Stack

| Technology | Purpose |
|------------|---------|
| **Streamlit** | Web framework and UI |
| **Plotly** | Interactive charts (bar, radar, heatmap) |
| **Pandas** | Data manipulation and tables |
| **CSS** | Custom glassmorphism dark theme |

---

## 👥 Team

| Member | Models | Notebook |
|--------|--------|----------|
| **Yashash** | K-Nearest Neighbors, CatBoost | `yashash_simulated_work.ipynb` |
| **Jagath** | XGBoost, Gradient Boosting | `jagath_simulated_work.ipynb` |
| **Koushik** | Decision Tree, Random Forest | `koushik_simulated_work.ipynb` |

---

## 📄 License

This project is for academic/educational purposes.
