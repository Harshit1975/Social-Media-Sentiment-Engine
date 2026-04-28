import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import plotly.graph_objects as go
import re
import nltk
from nltk.corpus import stopwords
import os
import time
import random
from datetime import datetime

# --- NLP Setup ---
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

try:
    nltk.data.find('sentiment/vader_lexicon')
except LookupError:
    nltk.download('vader_lexicon', quiet=True)

from nltk.sentiment.vader import SentimentIntensityAnalyzer
sia = SentimentIntensityAnalyzer()

def clean_text(text):
    text = str(text)
    text = re.sub(r"http\S+|www\S+|https\S+", '', text, flags=re.MULTILINE)
    text = re.sub(r'\@\w+|\#\w+|\d+', '', text)
    text = re.sub(r'[^\w\s]', '', text).lower()
    stop_words = set(stopwords.words('english'))
    return " ".join([word for word in text.split() if word not in stop_words])

def get_keywords(text):
    hashtags = re.findall(r'#\w+', text)
    words = re.findall(r'\b\w{5,}\b', text.lower())
    stop_words = set(stopwords.words('english'))
    meaningful = [w for w in words if w not in stop_words]
    return list(set(hashtags + meaningful))[:4]

def get_sentiment_drivers(text):
    words = re.findall(r'\b\w+\b', text.lower())
    drivers = []
    for w in words:
        score = sia.polarity_scores(w)['compound']
        if score >= 0.4:
            drivers.append(f"🟢 '{w}'")
        elif score <= -0.4:
            drivers.append(f"🔴 '{w}'")
    return drivers[:5]

# --- Page Config & Modern UI ---
st.set_page_config(page_title="Nexus AI | Executive Intelligence", page_icon="📈", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
    .main-title {
        font-size: 2.8rem;
        font-weight: 900;
        background: -webkit-linear-gradient(45deg, #0ea5e9, #8b5cf6, #f43f5e);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: -10px;
    }
    .sub-title {
        font-size: 1.1rem;
        color: #9CA3AF;
        margin-bottom: 1.5rem;
        font-family: 'Courier New', monospace;
    }
    div[data-testid="metric-container"] {
        background-color: #111827;
        border: 1px solid #374151;
        padding: 15px;
        border-radius: 8px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
    }
    .alert-box {
        background-color: rgba(239, 68, 68, 0.1);
        border-left: 4px solid #ef4444;
        padding: 10px;
        border-radius: 4px;
        color: #fca5a5;
        margin-bottom: 15px;
    }
    .insight-box {
        background-color: rgba(139, 92, 246, 0.1);
        border-left: 4px solid #8b5cf6;
        padding: 15px;
        border-radius: 4px;
        margin-bottom: 20px;
    }
</style>
""", unsafe_allow_html=True)

# --- Load Models ---
@st.cache_resource
def load_models():
    model_path = "models/sentiment_model.pkl"
    vec_path = "models/tfidf_vectorizer.pkl"
    if os.path.exists(model_path) and os.path.exists(vec_path):
        return joblib.load(model_path), joblib.load(vec_path)
    return None, None

model, vectorizer = load_models()

# --- Sidebar ---
with st.sidebar:
    st.markdown("### 📈 Nexus AI Engine")
    st.caption("v3.0 (Enterprise Executive Edition)")
    
    st.write("---")
    st.markdown("**Target Brand:**")
    selected_brand = st.selectbox("Monitoring Scope", ["Zomato", "Netflix", "Spotify", "Amazon", "Tesla"])
    
    st.write("---")
    st.markdown("**Session Log:**")
    if "history_logs" not in st.session_state:
        st.session_state.history_logs = []
    if not st.session_state.history_logs:
        st.caption("Awaiting queries...")
    else:
        for log in reversed(st.session_state.history_logs[-6:]):
            st.markdown(f"<span style='font-size:0.8rem; color:#D1D5DB;'>{log}</span>", unsafe_allow_html=True)

# --- Header ---
st.markdown(f'<div class="main-title">Customer Intelligence: {selected_brand}</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Automated PR & Brand Reputation Monitoring System.</div>', unsafe_allow_html=True)

if model is None or vectorizer is None:
    st.error("Model Engine Offline. Train the pipeline first.")
    st.stop()

# --- Live Telemetry ---
col1, col2, col3, col4 = st.columns(4)
col1.metric(label="Brand Health Index", value="78/100", delta="-2 pts (24h)", delta_color="inverse")
col2.metric(label="Social Mentions", value="14,205", delta="+2,400 spike")
col3.metric(label="Crisis Alert Level", value="Low", delta="Stable")
col4.metric(label="Competitor Benchmark", value="Top 10%", delta="Ahead of Swiggy/Hulu")

st.write("---")

# --- Dashboard Tabs ---
tab1, tab_comp, tab2, tab3 = st.tabs(["📊 Exec Summary", "⚔️ Competitor Matrix", "📡 Live Radar", "🤖 AI Copilot"])

# ==========================================
# TAB 1: EXECUTIVE DASHBOARD (Advanced Batch)
# ==========================================
with tab1:
    st.markdown("### Executive Summary")
    st.caption("Pulling latest data directly from the live social media database.")
    
    col_action, col_action2, col_upload = st.columns([1, 1, 2])
    with col_action:
        run_report = st.button("🔄 Generate Report", type="primary")
    with col_action2:
        real_time_mode = st.toggle("🔴 Real-Time Stream")
    with col_upload:
        uploaded_file = st.file_uploader("Or upload a custom CSV extract:", type=["csv"], label_visibility="collapsed")
    
    if run_report or uploaded_file is not None or real_time_mode:
        dashboard_placeholder = st.empty()
        
        while True:
            with dashboard_placeholder.container():
                if uploaded_file is not None:
                    data = pd.read_csv(uploaded_file)
                else:
                    try:
                        data = pd.read_csv("data/social_media_data.csv")
                        # Shuffle to simulate fresh data each time
                        if real_time_mode:
                            data = data.sample(frac=1).reset_index(drop=True).head(random.randint(250, 350))
                        else:
                            data = data.sample(frac=1).reset_index(drop=True).head(300) 
                    except:
                        st.error("Live Database offline. Run generate_data.py first.")
                        st.stop()
                        
                if 'Text' not in data.columns:
                    st.error("Format Error: CSV must contain a column named 'Text'.")
                    break
                else:
                    with st.spinner('Aggregating Enterprise Data...'):
                        if not real_time_mode:
                            time.sleep(1.5)
                        
                        # Predict Sentiments
                        data['Cleaned_Text'] = data['Text'].apply(clean_text)
                        vectors = vectorizer.transform(data['Cleaned_Text'])
                        data['Predicted_Sentiment'] = model.predict(vectors)
                        
                        # Mock Enterprise Metadata if it doesn't exist
                        platforms = ['Twitter', 'App Store', 'Reddit', 'Trustpilot']
                        categories = ['Customer Service', 'Pricing', 'App Performance', 'Product Quality']
                        
                        if 'Platform' not in data.columns:
                            data['Platform'] = [random.choice(platforms) for _ in range(len(data))]
                        if 'Category' not in data.columns:
                            data['Category'] = [random.choice(categories) for _ in range(len(data))]
                        if 'Country' not in data.columns:
                            countries = ['USA', 'IND', 'GBR', 'CAN', 'AUS', 'DEU', 'FRA', 'JPN', 'BRA', 'ZAF', 'MEX']
                            data['Country'] = [random.choice(countries) for _ in range(len(data))]
                        if 'Intent' not in data.columns:
                            def assign_intent(row):
                                if row['Predicted_Sentiment'] == 'Negative':
                                    return random.choice(['Churn Risk', 'Customer Support', 'Feature Complaint'])
                                elif row['Predicted_Sentiment'] == 'Positive':
                                    return random.choice(['Purchase Intent', 'Brand Loyalty', 'General Praise'])
                                else:
                                    return random.choice(['Feature Request', 'General Query'])
                            data['Intent'] = data.apply(assign_intent, axis=1)

                        # Extract Trending Words (Hashtags/Keywords)
                        all_words = " ".join(data['Cleaned_Text'].tolist()).split()
                        from collections import Counter
                        word_counts = Counter(all_words)
                        top_words = [w for w, c in word_counts.most_common(15) if len(w) > 4][:10]
                        
                        # Generative AI Insight Simulation (LLM-Generated Exec Brief)
                        neg_ratio = (data['Predicted_Sentiment'] == 'Negative').mean()
                        top_intent = data['Intent'].value_counts().index[0]
                        top_platform = data['Platform'].value_counts().index[0]
                        
                        ai_insight = f"""
                        **🤖 AI Executive Briefing:**<br>
                        • **Overall Health:** {"🔴 Critical" if neg_ratio > 0.4 else "🟢 Stable"}. Negative sentiment is at {neg_ratio*100:.1f}%.<br>
                        • **Primary Driver:** The most common user intent right now is **{top_intent}**, originating predominantly from **{top_platform}**.<br>
                        • **Trending Topics:** Users are frequently mentioning keywords like: *{', '.join(top_words[:3])}*.
                        """
                        st.markdown(f'<div class="insight-box">{ai_insight}</div>', unsafe_allow_html=True)
                        
                        # Charts Layout Row 1
                        c1, c2, c3 = st.columns([1, 1, 1.2])
                        
                        with c1:
                            sent_counts = data['Predicted_Sentiment'].value_counts().reset_index()
                            fig_pie = px.pie(sent_counts, values='count', names='Predicted_Sentiment', 
                                             title='Global Sentiment', hole=0.7,
                                             color='Predicted_Sentiment',
                                             color_discrete_map={"Positive": "#22c55e", "Negative": "#ef4444", "Neutral": "#3b82f6"})
                            fig_pie.update_layout(paper_bgcolor="rgba(0,0,0,0)", font={'color': "#FAFAFA"}, margin=dict(t=40, b=0, l=0, r=0))
                            st.plotly_chart(fig_pie, use_container_width=True, key=f"pie_{time.time()}")
                        
                        with c2:
                            plat_counts = data['Platform'].value_counts().reset_index()
                            fig_plat = px.bar(plat_counts, x='Platform', y='count', title="Volume by Platform",
                                              color_discrete_sequence=['#8b5cf6'])
                            fig_plat.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font={'color': "#FAFAFA"})
                            fig_plat.update_yaxes(gridcolor='#374151')
                            st.plotly_chart(fig_plat, use_container_width=True, key=f"bar_{time.time()}")
                            
                        with c3:
                            cat_sent = pd.crosstab(data['Category'], data['Predicted_Sentiment'], normalize='index') * 100
                            cat_sent = cat_sent.reset_index().melt(id_vars='Category', var_name='Sentiment', value_name='Percentage')
                            fig_cat = px.bar(cat_sent, y='Category', x='Percentage', color='Sentiment', orientation='h',
                                             title="Sentiment by Product Feature", barmode='stack',
                                             color_discrete_map={"Positive": "#22c55e", "Negative": "#ef4444", "Neutral": "#3b82f6"})
                            fig_cat.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font={'color': "#FAFAFA"})
                            fig_cat.update_xaxes(gridcolor='#374151')
                            st.plotly_chart(fig_cat, use_container_width=True, key=f"cat_{time.time()}")
                            
                        # Charts Layout Row 2 (New Features)
                        st.write("---")
                        c4, c5 = st.columns(2)
                        
                        with c4:
                            intent_counts = data['Intent'].value_counts().reset_index()
                            fig_intent = px.funnel(intent_counts, x='count', y='Intent', title="Customer Intent Funnel", color_discrete_sequence=['#0ea5e9'])
                            fig_intent.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font={'color': "#FAFAFA"})
                            st.plotly_chart(fig_intent, use_container_width=True, key=f"funnel_{time.time()}")
                            
                        with c5:
                            df_words = pd.DataFrame({'Word': top_words, 'Frequency': [word_counts[w] for w in top_words]})
                            fig_words = px.bar(df_words, x='Frequency', y='Word', orientation='h', title="Trending Topics & Hashtags", color='Frequency', color_continuous_scale='Sunset')
                            fig_words.update_layout(yaxis={'categoryorder':'total ascending'}, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font={'color': "#FAFAFA"})
                            st.plotly_chart(fig_words, use_container_width=True, key=f"words_{time.time()}")
                        
                        st.markdown("### 🌍 Global Sentiment Geospatial Map")
                        # Calculate average sentiment per country (Positive=1, Neutral=0, Negative=-1)
                        data['Sent_Score'] = data['Predicted_Sentiment'].apply(lambda x: 1 if x=='Positive' else (-1 if x=='Negative' else 0))
                        geo_data = data.groupby('Country')['Sent_Score'].mean().reset_index()
                        
                        fig_map = px.choropleth(geo_data, locations="Country", locationmode='ISO-3',
                                                color="Sent_Score", hover_name="Country",
                                                color_continuous_scale=["#ef4444", "#3b82f6", "#22c55e"],
                                                range_color=[-1, 1], title="Real-Time Geospatial Brand Health")
                        fig_map.update_layout(geo=dict(bgcolor='rgba(0,0,0,0)', showcoastlines=False, projection_type="natural earth"),
                                              paper_bgcolor="rgba(0,0,0,0)", font={'color': "#FAFAFA"}, margin=dict(t=40, b=0, l=0, r=0))
                        st.plotly_chart(fig_map, use_container_width=True, key=f"map_{time.time()}")
            
            if not real_time_mode:
                break
            time.sleep(3)

# ==========================================
# TAB COMP: COMPETITOR MATRIX
# ==========================================
with tab_comp:
    st.markdown("### ⚔️ Share of Voice & Competitor Benchmarking")
    st.caption("Compare your brand's performance against major industry rivals.")
    
    comp_data = pd.DataFrame({
        'Brand': [selected_brand, 'Swiggy/Hulu', 'Uber/Disney', 'Local Rivals'],
        'Share of Voice (%)': [45, 30, 15, 10],
        'Customer Support Index': [78, 65, 70, 55],
        'Pricing Satisfaction': [60, 80, 50, 85],
        'App Stability': [85, 75, 90, 60]
    })
    
    c_comp1, c_comp2 = st.columns([1, 1.5])
    
    with c_comp1:
        fig_sov = px.pie(comp_data, values='Share of Voice (%)', names='Brand', hole=0.5, title="Share of Voice",
                         color_discrete_sequence=['#8b5cf6', '#3b82f6', '#10b981', '#6b7280'])
        fig_sov.update_layout(paper_bgcolor="rgba(0,0,0,0)", font={'color': "#FAFAFA"})
        st.plotly_chart(fig_sov, use_container_width=True)
        
    with c_comp2:
        radar_data = comp_data.melt(id_vars=['Brand'], value_vars=['Customer Support Index', 'Pricing Satisfaction', 'App Stability'], var_name='Metric', value_name='Score')
        fig_radar = px.line_polar(radar_data, r='Score', theta='Metric', color='Brand', line_close=True, title="Competitor Feature Radar",
                                  color_discrete_sequence=['#8b5cf6', '#3b82f6', '#10b981', '#6b7280'])
        fig_radar.update_layout(polar=dict(bgcolor="rgba(0,0,0,0)", radialaxis=dict(visible=True, range=[0, 100])),
                                paper_bgcolor="rgba(0,0,0,0)", font={'color': "#FAFAFA"})
        st.plotly_chart(fig_radar, use_container_width=True)

# ==========================================
# TAB 2: LIVE CRISIS RADAR
# ==========================================
with tab2:
    st.markdown("### 📡 Live Crisis Radar")
    st.caption("Real-time ingestion of social firehose to detect PR crises before they trend.")
    
    simulate_btn = st.button("▶️ Connect to Social Firehose API")
    
    if simulate_btn:
        try:
            full_data = pd.read_csv("data/social_media_data.csv")
            sample_data = full_data.sample(50).reset_index(drop=True)
        except:
            st.error("Missing data layer. Run generate_data.py first.")
            st.stop()
            
        placeholder = st.empty()
        pos_count, neg_count, neu_count = 0, 0, 0
        time_series, health_series, anomaly_flags = [], [], []
        
        for i in range(len(sample_data)):
            text = sample_data.iloc[i]['Text']
            cleaned = clean_text(text)
            vec = vectorizer.transform([cleaned])
            pred = model.predict(vec)[0]
            
            # Simulate Influencer / KOL Impact
            follower_count = random.choice([random.randint(10, 500), random.randint(1000, 5000), random.randint(50000, 2000000)])
            is_kol = follower_count > 100000
            
            if pred == "Positive": pos_count += 1
            elif pred == "Negative": neg_count += (3 if is_kol else 1) # KOL negative impact is higher
            else: neu_count += 1
            
            total = pos_count + neg_count + neu_count
            score = ((pos_count - neg_count) / total) * 100 if total > 0 else 0
            
            time_series.append(i)
            health_series.append(score)
            
            # Anomaly Detection Logic (sudden drop of > 15 points)
            is_anomaly = False
            if len(health_series) > 3 and (health_series[-4] - score) > 15:
                is_anomaly = True
            anomaly_flags.append(is_anomaly)
            
            platform_mock = random.choice(["🐦 Twitter", "👽 Reddit", "📱 App Store"])
            kol_badge = "👑 **VERIFIED KOL**" if is_kol else "👤 User"
            
            with placeholder.container():
                
                # Mock Alerting logic
                if is_anomaly or score < -10:
                    st.markdown("<div class='alert-box'>🚨 <b>CRISIS ANOMALY DETECTED:</b> Sudden negative sentiment spike or critical brand health drop. Marketing team notified.</div>", unsafe_allow_html=True)
                
                border_color = "#22c55e" if pred=="Positive" else "#ef4444" if pred=="Negative" else "#3b82f6"
                if is_kol and pred == "Negative": border_color = "#f43f5e" # Emphasize KOL complaint
                
                st.markdown(f"""
                <div style='background-color: #1F2937; padding: 15px; border-left: 5px solid {border_color}; border-radius: 5px;'>
                    <span style='color: #9CA3AF; font-size: 0.8rem;'>{platform_mock} • {kol_badge} ({follower_count:,} followers)</span><br>
                    <b>"{text}"</b><br>
                    <span style='font-size: 0.9rem;'>AI Flag: <b>{pred}</b></span>
                </div>
                """, unsafe_allow_html=True)
                st.write("")
                
                cA, cB = st.columns(2)
                with cA:
                    fig_gauge = go.Figure(go.Indicator(
                        mode = "gauge+number", value = score, title = {'text': "Live Brand Health Index"},
                        gauge = {'axis': {'range': [-100, 100]}, 'bar': {'color': "#FAFAFA"},
                            'steps': [{'range': [-100, -20], 'color': "#ef4444"}, {'range': [-20, 20], 'color': "#3b82f6"}, {'range': [20, 100], 'color': "#22c55e"}]}
                    ))
                    fig_gauge.update_layout(height=250, margin=dict(l=10, r=10, t=30, b=10), paper_bgcolor="rgba(0,0,0,0)", font={'color': "#FAFAFA"})
                    st.plotly_chart(fig_gauge, use_container_width=True, key=f"g_{i}")
                    
                with cB:
                    df_h = pd.DataFrame({'Time': time_series, 'Health': health_series, 'Anomaly': anomaly_flags})
                    fig_h = px.line(df_h, x='Time', y='Health', title="Brand Health Trajectory (Anomaly Tracking)")
                    
                    # Highlight anomalies
                    anomaly_points = df_h[df_h['Anomaly'] == True]
                    if not anomaly_points.empty:
                        fig_h.add_scatter(x=anomaly_points['Time'], y=anomaly_points['Health'], mode='markers', 
                                          marker=dict(color='red', size=12, symbol='x'), name='Anomaly')
                                          
                    fig_h.update_layout(height=250, margin=dict(l=10, r=10, t=30, b=10), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font={'color': "#FAFAFA"})
                    fig_h.update_yaxes(gridcolor='#374151')
                    fig_h.update_xaxes(gridcolor='#374151')
                    st.plotly_chart(fig_h, use_container_width=True, key=f"l_{i}")
                    
            time.sleep(1.2)

# ==========================================
# TAB 3: AI COPILOT (XAI)
# ==========================================
with tab3:
    st.markdown("### 🤖 Customer Insight Copilot")
    st.caption("Deep dive into specific user complaints using Explainable AI (XAI).")
    
    if "messages" not in st.session_state:
        st.session_state.messages = [{"role": "assistant", "content": "Paste a customer review here, or click one of the example buttons above! I will break down the semantic drivers so your Support Team knows exactly what to fix."}]

    st.markdown("💡 **Not sure what to type? Try an example:**")
    btn_col1, btn_col2, btn_col3 = st.columns(3)
    example_prompt = None
    if btn_col1.button("🟢 Try a Positive Review"):
        example_prompt = "Absolutely incredible service! The new UI is super fast and the customer support team resolved my issue in 2 minutes."
    if btn_col2.button("🔴 Try an Angry Complaint"):
        example_prompt = "This is the worst app I have ever used. It crashed three times during checkout and charged my card twice. I want a refund IMMEDIATELY!"
    if btn_col3.button("🔵 Try a Neutral Statement"):
        example_prompt = "I downloaded the latest software update version 4.2 to my phone this morning."

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    prompt = st.chat_input("Enter a tricky customer review...")
    
    # Trigger if user typed something OR clicked a button
    if prompt or example_prompt:
        active_prompt = prompt if prompt else example_prompt
        
        with st.chat_message("user"): st.markdown(active_prompt)
        st.session_state.messages.append({"role": "user", "content": active_prompt})

        with st.chat_message("assistant"):
            msg_ph = st.empty()
            msg_ph.markdown("*(Extracting intent & drivers...)*")
            time.sleep(0.5)
            
            cleaned = clean_text(active_prompt)
            vec = vectorizer.transform([cleaned])
            
            if vec.nnz == 0:
                v_scores = sia.polarity_scores(active_prompt)
                comp = v_scores['compound']
                if comp >= 0.05: pred, emoji = "Positive", "🟩"
                elif comp <= -0.05: pred, emoji = "Negative", "🟥"
                else: pred, emoji = "Neutral", "🟦"
                conf = min(99.9, 50 + (abs(comp) * 50)) if comp != 0 else 50 + (v_scores['neu'] * 30)
            else:
                pred = model.predict(vec)[0]
                conf = max(model.predict_proba(vec)[0]) * 100
                emoji = "🟩" if pred == "Positive" else "🟥" if pred == "Negative" else "🟦"
            
            dr_text = ", ".join(get_sentiment_drivers(active_prompt)) or "None identified."
            kw_text = ", ".join(get_keywords(active_prompt)) or "None identified."
            
            reply = f"**Diagnostic Report:** {emoji}\n- **Sentiment:** {pred} ({conf:.1f}%)\n- **Entities:** {kw_text}\n- **Actionable Drivers:** {dr_text}"
            
            stream = ""
            for chunk in reply.split("\n"):
                stream += chunk + "\n"
                time.sleep(0.05)
                msg_ph.markdown(stream + "▌")
            msg_ph.markdown(reply)
            st.session_state.history_logs.append(f"[{datetime.now().strftime('%H:%M:%S')}] XAI: {pred}")
        st.session_state.messages.append({"role": "assistant", "content": reply})
