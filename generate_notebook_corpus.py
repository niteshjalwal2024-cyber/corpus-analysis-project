import nbformat as nbf

nb = nbf.v4.new_notebook()

text_intro = """\
# Analyzing Large Text Corpora using NLP and Text Mining

This notebook focuses on **Macro-Analytics** for large document collections (a Corpus). Instead of extracting specific entities or modeling topics, we will run statistical analyses to understand the structure, vocabulary, and sentiment of the text at scale.

We are using the **Reuters News Corpus** containing over 10,000 news articles.
"""

code_setup = """\
import nltk
import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter
from nltk.corpus import reuters
from nltk.probability import FreqDist
from nltk.util import bigrams
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from wordcloud import WordCloud

# Set matplotlib to inline
%matplotlib inline

# Download the corpus and required tokenizers
nltk.download('reuters', quiet=True)
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)
"""

text_data = """\
## 1. Corpus Loading and Basic Statistics
Let's load the Reuters Corpus and look at its massive scale. We will calculate the total number of words (tokens) and the specific unique words used (vocabulary).
"""

code_data = """\
# Get all file IDs in the corpus
file_ids = reuters.fileids()
print(f"Total News Documents Loaded: {len(file_ids)}")

# Get all words (tokens) built into the corpus
all_words = reuters.words()
print(f"Total Words (Tokens) in Corpus: {len(all_words):,}")

# Calculate Unique Vocabulary
vocab = set(w.lower() for w in all_words if w.isalpha())
print(f"Unique Vocabulary Size: {len(vocab):,}")

# Lexical Richness (Unique words / Total Words)
lexical_richness = len(vocab) / len(all_words)
print(f"Lexical Richness: {lexical_richness:.4f} (approx {lexical_richness*100:.2f}% of the words are unique)")
"""

text_ngrams = """\
## 2. N-Gram Frequency Analysis
Instead of just looking at single words, we can find the most common pairs of words (Bigrams). This helps us see what specific phrases news reporters use most frequently.
"""

code_ngrams = """\
# Filter out short words and standard stop words (the, of, a)
stop_words = set(nltk.corpus.stopwords.words('english'))
meaningful_words = [w.lower() for w in all_words if w.isalpha() and w.lower() not in stop_words]

# Generate Bigrams
corpus_bigrams = list(bigrams(meaningful_words))

# Calculate frequencies
fd_bigrams = FreqDist(corpus_bigrams)
top_10_bigrams = fd_bigrams.most_common(10)

print("Top 10 Most Frequent 2-Word Phrases (Bigrams):")
for phrase, count in top_10_bigrams:
    print(f"- {' '.join(phrase)}: {count}")
"""

text_sentiment = """\
## 3. Large-Scale Sentiment Analysis with VADER
VADER (Valence Aware Dictionary and sEntiment Reasoner) is an advanced algorithm specifically tuned for understanding emotional tone in text. We will analyze the sentiment of a random subset of 500 documents to gauge the overall 'mood' of the news.
"""

code_sentiment = """\
analyzer = SentimentIntensityAnalyzer()
import random

# Take a sample of 500 documents to analyze quickly
sample_files = random.sample(file_ids, 500)
sentiments = []

for file_id in sample_files:
    raw_text = reuters.raw(file_id)
    # Get the compound score (-1 is very negative, +1 is very positive)
    score = analyzer.polarity_scores(raw_text)['compound']
    
    classification = "Neutral"
    if score > 0.05: classification = "Positive"
    elif score < -0.05: classification = "Negative"
        
    sentiments.append(classification)

# Aggregate the results
sentiment_counts = Counter(sentiments)
df_sentiments = pd.DataFrame.from_dict(sentiment_counts, orient='index', columns=['Count'])

print("Sentiment Distribution across the 500 sampled documents:")
print(df_sentiments)

# Plot
df_sentiments.plot.pie(y='Count', figsize=(6, 6), autopct='%1.1f%%', title="News Sentiment Distribution", legend=False)
plt.show()
"""

text_viz = """\
## 4. Visualizing the Corpus with a WordCloud
Finally, we can graphically represent the corpus' vocabulary using a WordCloud.
"""

code_viz = """\
# Grab a sample of continuous text from the corpus to feed the wordcloud
sample_text = " ".join(reuters.words(fileids=file_ids[:50]))

wordcloud = WordCloud(width=800, height=400, background_color='white', max_words=100).generate(sample_text)

plt.figure(figsize=(10, 5))
plt.imshow(wordcloud, interpolation='bilinear')
plt.axis("off")
plt.title("Reuters News Keyword Cloud")
plt.show()
"""

nb['cells'] = [
    nbf.v4.new_markdown_cell(text_intro),
    nbf.v4.new_code_cell(code_setup),
    nbf.v4.new_markdown_cell(text_data),
    nbf.v4.new_code_cell(code_data),
    nbf.v4.new_markdown_cell(text_ngrams),
    nbf.v4.new_code_cell(code_ngrams),
    nbf.v4.new_markdown_cell(text_sentiment),
    nbf.v4.new_code_cell(code_sentiment),
    nbf.v4.new_markdown_cell(text_viz),
    nbf.v4.new_code_cell(code_viz)
]

with open('corpus_analysis.ipynb', 'w') as f:
    nbf.write(nb, f)
