import pandas as pd
import random
import os

def generate_synthetic_data(num_samples=1000):
    """
    Generates a synthetic dataset of social media comments and their sentiments.
    This simulates a real-world dataset that a company might extract from Twitter or YouTube.
    """
    
    positive_phrases = [
        "Absolutely love this product!",
        "The new update is fantastic.",
        "Great customer service, highly recommended.",
        "I'm so happy with my purchase.",
        "This is the best thing I've bought all year.",
        "Amazing experience, will use again.",
        "Five stars! Excellent quality.",
        "So glad I found this. It works perfectly.",
        "Incredible performance, very impressed.",
        "Kudos to the team for this awesome feature."
    ]
    
    negative_phrases = [
        "Terrible experience, complete waste of money.",
        "The app keeps crashing after the new update.",
        "Worst customer service ever.",
        "I hate this product, it doesn't work.",
        "Do not buy this, it's a scam.",
        "Very disappointed with the quality.",
        "Delivery was super late, very frustrating.",
        "Horrible design, very hard to use.",
        "I want a refund, this is garbage.",
        "Never using this service again."
    ]
    
    neutral_phrases = [
        "The package arrived today.",
        "I updated the app to the latest version.",
        "It's okay, nothing special.",
        "The product works as described.",
        "I have mixed feelings about this.",
        "Just average.",
        "Customer support replied in 24 hours.",
        "The color is slightly different from the picture.",
        "Let's see how long this lasts.",
        "Standard delivery."
    ]
    
    data = []
    
    # Generate balanced dataset
    for _ in range(num_samples // 3):
        data.append({"Text": random.choice(positive_phrases), "Sentiment": "Positive"})
        data.append({"Text": random.choice(negative_phrases), "Sentiment": "Negative"})
        data.append({"Text": random.choice(neutral_phrases), "Sentiment": "Neutral"})
        
    df = pd.DataFrame(data)
    
    # Shuffle the dataset
    df = df.sample(frac=1).reset_index(drop=True)
    
    # Add some noise to simulate real social media data (urls, special characters, mixed case)
    def add_noise(text):
        if random.random() < 0.2:
            text += " http://link.com/" + str(random.randint(100, 999))
        if random.random() < 0.2:
            text = text.lower()
        if random.random() < 0.1:
            text = text.upper()
        if random.random() < 0.3:
            text += " #trending #viral"
        return text
        
    df["Text"] = df["Text"].apply(add_noise)
    
    os.makedirs("data", exist_ok=True)
    df.to_csv("data/social_media_data.csv", index=False)
    print(f"Successfully generated {len(df)} samples and saved to data/social_media_data.csv")

if __name__ == "__main__":
    generate_synthetic_data(1500)
