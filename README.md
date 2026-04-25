# Parkinson's Disease Detection

A machine learning project to detect Parkinson's disease from biomedical voice measurements using multiple algorithms, with an interactive Streamlit web UI.

---

## Dataset

- **Source**: [UCI ML Repository – Parkinson's Disease Data Set (id=174)](https://archive.ics.uci.edu/dataset/174/parkinsons)
- **Samples**: 195 voice recordings from 31 people (23 with Parkinson's, 8 healthy)
- **Features**: 22 biomedical voice measurements (MDVP:Fo, Jitter, Shimmer, HNR, RPDE, DFA, etc.)
- **Target**: `status` — 1 = Parkinson's, 0 = Healthy

---

## Models & Performance (Test Set)

| Model | Accuracy | ROC-AUC |
|---|---|---|
| Random Forest | 92.3% | 99.0% |
| XGBoost | 92.3% | 99.0% |
| KNN | 92.3% | 97.9% |
| SVM | 89.7% | 95.9% |
| Logistic Regression | 89.7% | 93.5% |

All models were tuned with **GridSearchCV (5-fold cross-validation)**.

---

## Project Structure

```
parkinson-s-disease/
├── Parkinsons.ipynb        # Full EDA + model training notebook
├── app.py                  # Streamlit web app (5-model prediction UI)
├── train_new_models.py     # Script to train LR & KNN models
├── requirements.txt        # Python dependencies
├── model/
│   ├── parkinsons_model.pkl       # Random Forest (Pipeline)
│   ├── parkinsons_xgb_model.pkl   # XGBoost
│   ├── parkinsons_svm_model.pkl   # SVM
│   ├── parkinsons_lr_model.pkl    # Logistic Regression (Pipeline)
│   ├── parkinsons_knn_model.pkl   # KNN (Pipeline)
│   └── feature_columns.pkl        # Feature names
└── .gitignore
```

---

## Installation & Running

### 1. Clone the repository
```bash
git clone https://github.com/Taukeer1256/parkinson-s-disease.git
cd parkinson-s-disease
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Streamlit app
```bash
streamlit run app.py
```

Then open **http://localhost:8501** in your browser.

---

## Web App Features

- **5 ML models** selectable from the sidebar
- **22 voice feature inputs** with default values pre-filled
- After prediction: a **bar chart comparing all 5 models simultaneously**
- **Model comparison table** at the bottom of the page
- Sidebar **"Show model comparison"** checkbox for quick stats

---

## Technologies Used

- Python 3.10+
- scikit-learn (Random Forest, SVM, Logistic Regression, KNN)
- XGBoost
- Streamlit
- pandas, numpy, matplotlib
- ucimlrepo (dataset loader)
