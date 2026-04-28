# 📈 Nexus AI: Social Media Sentiment Engine

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)](https://streamlit.io/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Machine%20Learning-orange.svg)](https://scikit-learn.org/)
[![Status](https://img.shields.io/badge/Status-Production%20Ready-success.svg)]()

> **Enterprise-Grade Customer Intelligence & Predictive PR Analytics Dashboard**

An advanced, real-time social media sentiment analytics platform featuring AI-powered executive briefings, competitor benchmarking, customer intent funnels, and automated crisis anomaly detection. Built for marketing executives, PR managers, and data professionals.

## 🚀 Live Demo

[![Streamlit App](https://img.shields.io/badge/Streamlit-App-orange.svg)](http://localhost:8501)
[![GitHub Repo](https://img.shields.io/badge/GitHub-Repository-black.svg)](https://github.com/Harshit1975/Social-Media-Sentiment-Engine)

**Access the live dashboard locally:** `streamlit run app/main.py`

## 📸 Dashboard Highlights

### 📊 Executive Summary & AI Briefing
*Real-time KPI metrics, global sentiment mapping, and an AI-generated written executive brief.*
> <img width="1707" height="804" alt="Screenshot 2026-04-28 124047" src="https://github.com/user-attachments/assets/85396d9e-951d-4830-a893-a314a5b22b05" />

### ⚔️ Competitor Matrix
*Radar and Pie charts comparing 'Share of Voice' and feature satisfaction against major rivals.*
> <img width="1534" height="602" alt="Screenshot 2026-04-28 124114" src="https://github.com/user-attachments/assets/ded3cbca-2b5a-4cab-bd3b-b15f561bd468" />

### 📡 Live Crisis Radar & KOL Tracking
*Live firehose ingestion simulating real-time posts, highlighting Verified Key Opinion Leaders (KOLs).*
> <img width="1588" height="784" alt="Screenshot 2026-04-28 124145" src="https://github.com/user-attachments/assets/592637af-5421-49a1-9c42-096a2407fef8" />

### 🤖 AI Copilot (Explainable AI)
*Deep dive into specific user complaints to extract actionable semantic drivers and root causes.*
> <img width="1592" height="865" alt="Screenshot 2026-04-28 124228" src="https://github.com/user-attachments/assets/88b52c61-ce56-4409-8c49-ed21817b3308" />

---

## 🌟 Key Enterprise Features

### 🎯 Core Analytics & Insights
- **🤖 AI Executive Briefing:** Automatically generates a 3-bullet NLP summary of current brand health.
- **🎯 Customer Intent Funnel:** Classifies posts beyond basic sentiment into actionable intents (e.g., Churn Risk, Purchase Intent, Feature Request).
- **📈 Trending Topics Extraction:** Real-time keyword extraction to identify viral hashtags and topics.
- **🌍 Global Geospatial Mapping:** Visualizes real-time brand health distributed across different countries.

### 🚨 Advanced Crisis Detection
- **🚨 Automated Anomaly Detection:** Real-time monitoring algorithm that flags sudden sentiment drops (>15 points) on the live trajectory graph.
- **👑 KOL (Key Opinion Leader) Tracking:** Identifies posts from high-follower accounts and applies heavy weighted multipliers to their impact on brand health.
- **⚠️ Automated Alerts:** Visual UI alerts trigger instantly when the brand health drops below critical thresholds.

### ⚔️ Competitor Intelligence
- **Share of Voice Analysis:** Instantly compare your brand mentions against key competitors.
- **Feature Radar Benchmarking:** Compare distinct product attributes (Customer Support, App Stability, Pricing) side-by-side with rivals.

## 🏗️ Architecture & Folder Structure

```text
Social-Media-Sentiment-Engine/
│
├── app/
│   └── main.py                   # Main Enterprise Streamlit Dashboard
├── data/
│   └── social_media_data.csv     # Synthetic Data Storage Layer
├── models/
│   ├── sentiment_model.pkl       # Trained Logistic Regression Model
│   └── tfidf_vectorizer.pkl      # NLP Text Vectorizer
├── src/
│   └── train_model.py            # Model training pipeline
├── docs/                         # Project Documentation
├── .gitignore                    # Git rules
├── README.md                     # Project Documentation
├── requirements.txt              # Dependencies
└── generate_data.py              # Synthetic Data Generator
```

## 🛠️ Installation & Setup

### Prerequisites
- Python 3.8+
- pip package manager
- Git

### Quick Start

1. **Clone the repository**
   ```bash
   git clone https://github.com/Harshit1975/Social-Media-Sentiment-Engine.git
   cd Social-Media-Sentiment-Engine
   ```

2. **Create and Activate Virtual Environment**
   ```bash
   # Windows:
   python -m venv venv
   venv\Scripts\activate
   
   # Mac/Linux:
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the Data Pipeline (Optional, to generate fresh data)**
   ```bash
   python generate_data.py
   python src/train_model.py
   ```

5. **Launch the Professional Dashboard**
   ```bash
   streamlit run app/main.py
   ```
   *Open `http://localhost:8501` in your browser.*

## 🔬 Technical Specifications

### NLP Pipeline & Models
- **Text Preprocessing:** NLTK Stopword removal, RegEx cleaning (URLs, tags, numeric data).
- **Feature Extraction:** `TfidfVectorizer` mapping text to multidimensional numerical vectors.
- **Classification Model:** Supervised `LogisticRegression` for discrete class prediction (Positive, Negative, Neutral).
- **Explainability (XAI):** VADER Sentiment Intensity Analyzer utilized for fallback polarity scoring and single-word driver extraction.

### Real-Time Simulation
- **Data Ingestion:** Simulates live API firehose by generating random slices of permutation data.
- **UI Responsiveness:** Utilizes `st.empty` and infinite loops to isolate re-renders without breaking application state.

## 🤝 Contributing
Contributions are always welcome! 
1. Fork the Project
2. Create your Feature Branch (`git checkout -b feature/AmazingFeature`)
3. Commit your Changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the Branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 License
This project is licensed under the MIT License - see the LICENSE file for details.

---

<div align="center">

**📈 Nexus AI Engine** | Professional Customer Intelligence Platform

*Built for the next generation of data-driven brand management.*

[⭐ Star this repo](https://github.com/Harshit1975/Social-Media-Sentiment-Engine) • [🚀 Launch Demo](http://localhost:8501)

</div>
