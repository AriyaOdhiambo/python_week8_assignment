# cord19_analysis.py
# End-to-end workflow for exploring the CORD-19 metadata.csv dataset

# ---------------------------
# PART 1: Data Loading & Basic Exploration
# ---------------------------

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import streamlit as st

# Load dataset
df = pd.read_csv("metadata.csv", low_memory=False)

# Inspect structure
print("Shape of dataset:", df.shape)
print("\nData types:")
print(df.dtypes)
print("\nFirst 5 rows:")
print(df.head())

# Missing values overview
print("\nMissing values per column:")
print(df.isnull().sum())

# Summary statistics for numerical columns
print("\nBasic statistics:")
print(df.describe())


# ---------------------------
# PART 2: Data Cleaning & Preparation
# ---------------------------

# Convert publish_time to datetime
df['publish_time'] = pd.to_datetime(df['publish_time'], errors='coerce')

# Extract year from publish_time
df['year'] = df['publish_time'].dt.year

# Example feature: abstract word count
df['abstract_word_count'] = df['abstract'].fillna("").apply(lambda x: len(x.split()))

# Drop columns with too many missing values (optional threshold, e.g. >70% missing)
missing_ratio = df.isnull().mean()
cols_to_drop = missing_ratio[missing_ratio > 0.7].index
df_clean = df.drop(columns=cols_to_drop)

print("\nDropped columns (too many NaNs):", list(cols_to_drop))


# ---------------------------
# PART 3: Data Analysis & Visualization
# ---------------------------

# 1. Publications by year
year_counts = df_clean['year'].value_counts().sort_index()

plt.figure(figsize=(8,5))
sns.barplot(x=year_counts.index, y=year_counts.values, color="skyblue")
plt.title("Publications by Year")
plt.xlabel("Year")
plt.ylabel("Number of Papers")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("pubs_by_year.png")
plt.close()

# 2. Top publishing journals
top_journals = (
    df_clean['journal']
    .value_counts()
    .head(10)
)

plt.figure(figsize=(8,5))
sns.barplot(y=top_journals.index, x=top_journals.values, color="salmon")
plt.title("Top Journals Publishing COVID-19 Research")
plt.xlabel("Number of Papers")
plt.ylabel("Journal")
plt.tight_layout()
plt.savefig("top_journals.png")
plt.close()

# 3. Frequent words in titles (basic word frequency)
from collections import Counter
import re

def preprocess_title(title):
    if pd.isnull(title):
        return []
    words = re.findall(r'\b\w+\b', title.lower())
    stopwords = set(["the", "of", "and", "in", "to", "a", "for", "on", "with", "by"])
    return [w for w in words if w not in stopwords and len(w) > 2]

all_words = []
df_clean['title'].dropna().apply(lambda t: all_words.extend(preprocess_title(t)))
word_freq = Counter(all_words).most_common(20)

# Word cloud
wc = WordCloud(width=800, height=400, background_color="white").generate_from_frequencies(dict(word_freq))
wc.to_file("wordcloud_titles.png")


# ---------------------------
# PART 4: Streamlit Application
# ---------------------------

# Save this section in a separate file: app.py
# Run with: streamlit run app.py

"""
# app.py
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

st.title("CORD-19 Data Explorer")
st.write("Simple exploration of COVID-19 research papers")

# Load cleaned data
df = pd.read_csv('metadata.csv', low_memory=False)
df['publish_time'] = pd.to_datetime(df['publish_time'], errors='coerce')
df['year'] = df['publish_time'].dt.year

# Interactive year filter
year_range = st.slider("Select year range", int(df['year'].min()), int(df['year'].max()), (2020, 2021))
filtered = df[(df['year'] >= year_range[0]) & (df['year'] <= year_range[1])]

st.write("Filtered dataset:", filtered.shape)
st.dataframe(filtered.head())

# Publications by year
year_counts = filtered['year'].value_counts().sort_index()
fig, ax = plt.subplots()
ax.bar(year_counts.index, year_counts.values)
ax.set_title("Publications by Year")
st.pyplot(fig)

# Top Journals
top_journals = filtered['journal'].value_counts().head(10)
fig, ax = plt.subplots()
ax.barh(top_journals.index, top_journals.values)
ax.set_title("Top Journals")
st.pyplot(fig)
"""

# ---------------------------
# PART 5: Documentation & Reflection
# ---------------------------

"""
Final Notes:
- This script demonstrates loading, cleaning, analyzing, and visualizing CORD-19 metadata.
- Outputs: charts saved as PNGs (pubs_by_year.png, top_journals.png, wordcloud_titles.png).
- A Streamlit app (app.py) enables interactive exploration.
- Challenges: dataset size (large), missing values, text preprocessing.
- Learnings: importance of incremental debugging, modular pipeline (cleaning → analysis → visualization).
"""
