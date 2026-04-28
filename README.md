# Social Media Sentiment Analysis Dashboard

## 1️⃣ PROJECT EXPLANATION

### What is Social Media Sentiment Analysis?
**Simple Language:** It’s like having a smart assistant read thousands of social media posts, comments, or reviews and instantly telling you if people are happy, angry, or just sharing information. It categorizes public opinions into Positive, Negative, or Neutral.
**Technical Language:** It is an application of Natural Language Processing (NLP) and Machine Learning (ML) that extracts subjective information from textual data. By vectorizing text and applying classification algorithms, it assigns polarity scores to determine the overall emotional tone.

### What Problem Does it Solve?
The internet generates massive amounts of data every second. It's impossible for humans to manually read and gauge public opinion. Sentiment analysis automates this, saving time and removing human bias.

### Why is it Important for Companies?
Companies need to know what their customers think about their products, marketing campaigns, or brand overall. Without sentiment analysis, a brand might not realize a PR crisis is brewing until it's too late.

### How Brands Use It
- **Feedback & Complaints:** Finding disgruntled customers quickly and resolving their issues.
- **Product Reviews:** Understanding which features people love and which they hate.
- **Campaign Performance:** Measuring if a new ad is being received well.
- **Brand Reputation:** Tracking public perception over time.

### Real-World Examples
- **Amazon/Flipkart:** Analyzing product reviews to rank sellers and improve product recommendations.
- **Zomato/Swiggy:** Identifying patterns in food quality complaints or delivery delays.
- **Netflix:** Gauging audience reaction to a new show's trailer on Twitter or YouTube.

**Complete Workflow:**
`Social media text data` → `Cleaning` → `Preprocessing` → `NLP feature extraction (TF-IDF)` → `ML model` → `Sentiment prediction` → `Dashboard` → `Insights`

---

## 2️⃣ CHOOSE THE BEST BEGINNER-FRIENDLY TECH STACK

**Selected Approach: Option B (Intermediate ML Version) - 🏆 BEST OPTION**
- **Tools/Libraries:** Python, Pandas, NLTK, Scikit-learn (TF-IDF + Logistic Regression), Streamlit, Plotly
- **Model Type:** Supervised Machine Learning
- **Difficulty:** Moderate (Perfect for students/portfolios)
- **Outcome:** A complete end-to-end ML pipeline with a trained model and interactive dashboard.

---

## 🌟 ENTERPRISE FEATURES HIGHLIGHT

To simulate a real-world enterprise product (like Sprinklr or Brandwatch), this dashboard includes:
- **🤖 AI Executive Briefing:** Automatically generates a 3-bullet NLP summary of current brand health.
- **⚔️ Competitor Benchmarking Matrix:** Radar and Pie charts to compare 'Share of Voice' and feature ratings against rivals.
- **🎯 Customer Intent Funnel:** Classifies posts beyond positive/negative into actionable intents (e.g., Churn Risk, Purchase Intent).
- **📈 Trending Topics Extraction:** Real-time keyword extraction to identify viral hashtags.
- **👑 KOL (Key Opinion Leader) Tracking:** Highlights posts from high-follower accounts and weights their impact heavily on the brand health score.
- **🚨 Automated Anomaly Detection:** Real-time monitoring algorithm that flags sudden sentiment drops on the trajectory graph.

---

## 3️⃣ COMPLETE PROJECT ARCHITECTURE

**Architecture Flow:**
1. **Input Data:** A CSV file containing synthetic social media comments.
2. **Text Cleaning Module:** Removes URLs, special characters, and numbers.
3. **Preprocessing Module:** Converts to lowercase and removes NLTK stopwords.
4. **Feature Extraction Module:** Converts clean text into numerical vectors using `TfidfVectorizer`.
5. **Sentiment Classification Model:** A trained `LogisticRegression` model predicting classes (Positive, Negative, Neutral).
6. **Dashboard Module:** A Streamlit app taking user input or CSV uploads.
7. **Output Insights:** Visualized using Plotly (Pie charts, Bar charts).

---

## 4️⃣ FULL IMPLEMENTATION PLAN

- **Phase 1:** Environment setup (venv, requirements.txt)
- **Phase 2:** Project folder creation
- **Phase 3:** Dataset creation (synthetic generation)
- **Phase 4 & 5:** Text cleaning & NLP preprocessing
- **Phase 6 & 7:** Feature extraction (TF-IDF) & Model training (Logistic Regression)
- **Phase 8:** Dashboard creation (Streamlit)
- **Phase 9:** Visualization and GitHub publishing

---

## 5️⃣ COMPLETE FOLDER STRUCTURE

```text
Social-Media-Sentiment-Analysis-Dashboard/
│
├── data/               # Raw and processed datasets (CSV files)
├── src/                # Core ML scripts
│   └── train_model.py  # Script to train and save the ML model
├── models/             # Saved models (.pkl files)
├── app/                # Streamlit dashboard application
│   └── main.py         # The Streamlit app code
├── README.md           # Project documentation
├── requirements.txt    # Python dependencies
└── generate_data.py    # Script to create the synthetic dataset
```

---

## 6️⃣ INSTALLATION AND ENVIRONMENT SETUP

**Prerequisites:** Python 3.8+ installed.

### Windows / Mac / Linux
```bash
# 1. Create Virtual Environment
python -m venv venv

# 2. Activate Virtual Environment
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate

# 3. Install Dependencies
pip install -r requirements.txt

# 4. Download NLTK data (run in python terminal or via script)
python -c "import nltk; nltk.download('stopwords')"
```

---

## 9️⃣ HOW TO RUN THE PROJECT

**Step 1: Generate Data**
```bash
python generate_data.py
```
*(Creates synthetic dataset at data/social_media_data.csv)*

**Step 2: Train the Model**
```bash
python src/train_model.py
```
*(Trains model and saves artifacts to models/)*

**Step 3: Launch Dashboard**
```bash
streamlit run app/main.py
```
*(Opens dashboard at http://localhost:8501)*

---

## 🔟 GITHUB UPLOAD STRATEGY

1. Initialize git: `git init`
2. Add files: `git add .`
3. Commit: `git commit -m "Initial commit"`
4. Push: `git push -u origin main`
