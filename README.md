# 💧 AquaSense – Water Intelligence Platform

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-blue?logo=python" />
  <img src="https://img.shields.io/badge/Streamlit-Deployment-red?logo=streamlit" />
  <img src="https://img.shields.io/badge/Machine%20Learning-Random%20Forest-green" />
  <img src="https://img.shields.io/badge/Status-Deployed-success" />
</p>

<p align="center">
  <b>An Intelligent Water Quality Analysis and Prediction Platform Powered by Machine Learning</b>
</p>

---

## 🌐 Live Application

**Try AquaSense here:**

🔗 https://aquasense-s9udmxrwsnwwlzgkfivwuq.streamlit.app/

---

## 📌 Project Overview

AquaSense is a machine learning-powered water intelligence platform designed to analyze water quality parameters and predict whether a given water sample is **Potable or Non-Potable**.

The platform uses a trained Random Forest Classifier to evaluate nine chemical and physical water quality measurements and generate predictions with probability scores.

It also provides interactive analytics, dataset insights, model performance metrics, and prediction history through an intuitive Streamlit dashboard.

## 🎯 Project Objectives

- Predict water potability using machine learning.
- Analyze important chemical and physical water quality parameters.
- Provide probability-based classification results.
- Visualize dataset statistics and missing values.
- Track previous water quality predictions.
- Build an interactive and accessible water intelligence dashboard.

## ✨ Key Features

### 1. Water Quality Prediction
- Enter nine water quality measurements.
- Predict whether water is potable or non-potable.
- Display potable and non-potable probability percentages.
- Apply an optimized classification threshold of 0.48.

### 2. Interactive Analytics Dashboard
- Dataset overview and class distribution.
- Feature statistics and descriptive analysis.
- Missing value visualization.
- Water quality data insights.

### 3. Machine Learning Model Information
- Random Forest Classifier.
- SimpleImputer preprocessing pipeline.
- Model evaluation metrics.
- Optimized classification threshold.

### 4. Prediction History
- View recently analyzed water samples.
- Track prediction timestamps.
- Review prediction probabilities.
- View total, potable, and non-potable analysis counts.

## 🧪 Input Parameters

The model uses nine input features:

| Parameter | Description |
|---|---|
| pH | Acidity or alkalinity of water |
| Hardness | Water hardness |
| Solids | Total Dissolved Solids (TDS) |
| Chloramines | Chloramine concentration |
| Sulfate | Sulfate concentration |
| Conductivity | Electrical conductivity |
| Organic Carbon | Organic carbon concentration |
| Trihalomethanes | Trihalomethane concentration |
| Turbidity | Water clarity measurement |

## 🤖 Machine Learning Implementation

**Algorithm:** Random Forest Classifier

**Preprocessing:** SimpleImputer Pipeline

**Prediction Method:** `predict_proba()`

**Classification Threshold:** 0.48

**Prediction Classes:**
- 0 – Non-Potable
- 1 – Potable

### Model Performance

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 64.48% |
| Balanced Accuracy | 62.09% |
| Potable Precision | 54.81% |
| Potable Recall | 51.17% |
| F1 Score | 52.93% |
| ROC-AUC | 0.6705 |

The classification threshold was optimized using out-of-fold cross-validation.

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data manipulation |
| NumPy | Numerical computation |
| Scikit-learn | Machine learning and preprocessing |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Streamlit | Interactive web application |
| Pickle | Model serialization |
| Git & GitHub | Version control and source code management |
| Streamlit Community Cloud | Application deployment |

## 📂 Project Structure

```text
AquaSense/
│
├── app/
│   └── app.py
│
├── data/
│   └── water_potability.csv
│
├── models/
│   ├── feature_columns.pkl
│   ├── optimal_threshold.pkl
│   └── water_potability_model.pkl
│
├── notebooks/
│   └── water_quality_analysis.ipynb
│
├── reports/
│
├── .gitignore
├── requirements.txt
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/sharandm27-eng/AquaSense.git
```

### 2. Navigate to the Project Directory

```bash
cd AquaSense
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Environment

Windows:

```bash
venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Application

```bash
streamlit run app/app.py
```

The application will open locally at:

`http://localhost:8501`

## 🚀 Deployment

AquaSense is deployed using **Streamlit Community Cloud** and integrated directly with the GitHub repository.

Live Application: https://aquasense-s9udmxrwsnwwlzgkfivwuq.streamlit.app/

Source Code: https://github.com/sharandm27-eng/AquaSense

## 🎓 Internship Project

This project was developed as part of the **VOIS Virtual Internship Programme**, organized in collaboration with **Edunet Foundation**.

The project provided practical exposure to:

- Machine Learning model development.
- Data preprocessing and exploratory data analysis.
- Model evaluation and optimization.
- Interactive dashboard development.
- GitHub version control.
- Cloud application deployment.

## ⚠️ Disclaimer

AquaSense provides experimental machine learning predictions based on the supplied water quality measurements. Predictions are not a substitute for certified laboratory testing or official drinking-water safety standards.

Always verify water safety through appropriate laboratory analysis.

## 👨‍💻 Author

**D.M. Sharan**

B.Tech – Computer Science and Engineering (AI & ML)

Presidency University, Bengaluru

GitHub: [@sharandm27-eng](https://github.com/sharandm27-eng)

---

<p align="center">
  💧 <b>AquaSense – Making Water Quality Analysis Smarter with Machine Learning.</b>
</p>

<p align="center">
  © 2026 AquaSense | VOIS Virtual Internship – Edunet Foundation
</p>
