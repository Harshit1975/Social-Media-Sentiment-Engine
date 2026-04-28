# Social Media Sentiment Analysis Dashboard - Interview Q&A

Here are common interview questions and answers based on this project to help you clear data science and NLP interviews.

### Q1: What is the purpose of this project, and what business problem does it solve?
**Answer:** The purpose of this project is to build an automated system that classifies social media text (like tweets or comments) into positive, negative, or neutral sentiment. It solves the business problem of manually monitoring brand reputation. Companies receive thousands of comments daily; this tool helps them quickly gauge customer satisfaction, identify PR crises, and measure campaign success in real-time.

### Q2: Why did you choose Logistic Regression instead of Deep Learning (like BERT)?
**Answer:** I chose Logistic Regression with TF-IDF because it is a lightweight, highly interpretable, and computationally efficient baseline model. Deep learning models like BERT are very powerful but require a GPU for fast training and inference, and they can be overkill for simple positive/negative classification. By establishing a strong baseline with Logistic Regression, I created a fast MVP (Minimum Viable Product). In an industry setting, I would use this as a baseline to measure the ROI of implementing a larger, more expensive model.

### Q3: Explain TF-IDF and why you used it over Bag of Words (BoW)?
**Answer:** TF-IDF stands for Term Frequency-Inverse Document Frequency.
- **TF** measures how often a word appears in a document.
- **IDF** measures how important a word is across the entire dataset. It penalizes very common words (like "the", "and") and rewards rare, meaningful words (like "terrible", "amazing").
I used TF-IDF over Bag of Words because BoW only counts frequencies, which gives too much weight to common, uninformative words. TF-IDF provides a more normalized and meaningful vector representation for the model to learn from.

### Q4: How did you clean the text data, and why is preprocessing important in NLP?
**Answer:** I cleaned the text by:
1. Using Regular Expressions (Regex) to remove URLs, hashtags, mentions (@), numbers, and special characters.
2. Converting all text to lowercase to ensure uniformity (so "Great" and "great" are treated identically).
3. Removing stopwords using NLTK to filter out words that don't contribute to sentiment (e.g., "is", "at", "which").
Preprocessing is crucial because noise in the text can confuse the model. A cleaner input leads to a more accurate and robust model.

### Q5: How would you improve the accuracy of this model?
**Answer:**
1. **Advanced Feature Engineering:** I could use N-grams (e.g., bigrams like "not good") to capture context that single words miss.
2. **Lemmatization:** Converting words to their base form (e.g., "running" to "run") to reduce vocabulary size.
3. **Advanced Models:** Upgrading to ensemble models (Random Forest, XGBoost) or Deep Learning models (LSTMs, Transformers like RoBERTa).
4. **Handling Imbalance:** If one sentiment dominates the dataset, I could use SMOTE to oversample minority classes.
5. **Real-time API Integration:** Instead of synthetic data, I could connect directly to the Twitter API or YouTube Data API for live streams.

### Q6: How does the Streamlit dashboard interact with your machine learning model?
**Answer:** The dashboard acts as the presentation layer. When a user inputs text or uploads a CSV, Streamlit takes that input and passes it to the pre-loaded `joblib` artifacts (the TF-IDF vectorizer and the Logistic Regression model). The vectorizer converts the new text into numbers, the model outputs the predicted class, and Streamlit immediately renders the result along with Plotly charts for visualizations.

### Q7: If a user types "This product is not bad," how would your current model handle it, and what are its limitations?
**Answer:** A limitation of simple TF-IDF with Logistic Regression is that it struggles with **negation** (e.g., "not bad" which is positive) and **sarcasm**. Since it looks at word frequencies, it might see "bad" and incorrectly predict "Negative". To fix this, I could introduce bigrams in the `TfidfVectorizer` (so "not bad" is treated as one feature) or upgrade to context-aware models like BERT, which read the whole sentence contextually.

### Q8: How would you deploy this project to a production environment?
**Answer:** For production, I would:
1. Dockerize the Streamlit app and the backend.
2. Deploy the Docker container to a cloud provider like AWS (ECS/EC2), Google Cloud Run, or Render.
3. If it needed to scale massively, I would decouple the ML model into a FastAPI microservice and keep Streamlit purely for the frontend, communicating via REST API.

### Q9: What evaluation metrics did you use, and why?
**Answer:** I used Accuracy, Precision, Recall, and the F1-Score, along with a Confusion Matrix. While Accuracy is good for balanced datasets, Precision and Recall are vital if the dataset is imbalanced. For instance, in identifying negative comments (customer complaints), a high Recall is crucial so the company doesn't miss angry customers, even if it means some false positives (lower Precision).
