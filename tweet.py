import pandas as pd
from datetime import datetime, timedelta
import random

# Generate example tweets
texts = [
    "I love the new features! 😍",
    "This update is terrible. #fail",
    "Not sure how I feel about this...",
    "Absolutely fantastic work by the team.",
    "Worst experience ever. Totally disappointed.",
    "I'm so excited about this launch! 🎉",
    "Why is this so buggy? Fix it asap.",
    "Such a positive change, finally!",
    "I don't care about this update.",
    "This is the best thing that happened this year.",
    "Ugh, so frustrating. #annoyed",
    "I'm neutral, let's see how it goes.",
    "Hate it. Worst ever.",
    "I'm happy with the improvements!",
    "This could be better.",
    "Wow, amazing performance.",
    "Disappointed but not surprised.",
    "Loving this update so far!",
    "Biggest fail of the year.",
    "Kudos to the developers! 👏",
]

# Expand to 50 tweets
texts = texts * 3
random.shuffle(texts)
texts = texts[:50]

# Generate timestamps over the last 10 days
base = datetime.now()
timestamps = [base - timedelta(hours=random.randint(0, 240)) for _ in range(50)]

# Create DataFrame
df = pd.DataFrame({
    "text": texts,
    "created_at": timestamps
})

# Save to CSV
df.to_csv("sample_tweets.csv", index=False)
print("✅ Generated 'sample_tweets.csv'")