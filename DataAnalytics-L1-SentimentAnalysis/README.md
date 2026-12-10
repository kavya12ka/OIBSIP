# Twitter US Airline Sentiment Analysis

Classifying airline-related tweets as **negative, neutral or positive** with classical NLP: text cleaning, TF-IDF features, and three models (Naive Bayes, Logistic Regression, Linear SVM). The models are compared with metrics suited to imbalanced classes, and their errors are analysed.

> Level 1 · Task 4 of the Data Analytics series

## Key Results

- **Best model: Linear SVM**, with macro-F1 0.723 and accuracy 0.781. Logistic Regression is essentially tied at macro-F1 0.722.
- Naive Bayes is clearly the weakest (macro-F1 0.604): it labels almost everything negative.
- About 22% of test tweets are misclassified, mostly sarcasm, mixed sentiment and noisy labels.

## Dataset

[Twitter US Airline Sentiment](https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment) (Crowdflower, Feb 2015): tweets about six US airlines, labelled negative, neutral or positive. It was chosen because it has three classes (IMDB 50K is binary only).

| Stage | Rows |
|---|---|
| Raw tweets | 14,640 |
| After removing 266 duplicates | 14,374 |
| After removing 30 tweets that were empty after cleaning | **14,344** |

Class distribution after cleaning:

| Class | Tweets | Share |
|---|---|---|
| Negative | 9,076 | 63.3% |
| Neutral | 3,016 | 21.0% |
| Positive | 2,252 | 15.7% |

The classes are imbalanced, so predicting "negative" for every tweet would already score about 63% accuracy. **Accuracy alone is misleading here**, so models are ranked by macro-F1.

![Sentiment distribution](images/01_sentiment_distribution.png)

![Word clouds per class](images/02_wordclouds.png)

## Methodology

1. **Clean**: drop duplicates and nulls, then lowercase, remove URLs, @mentions and punctuation, and expand contractions (`didn't` becomes `did not`).
2. **Tokenise, remove stopwords, lemmatise** (NLTK). Negations (`no`, `nor`, `not`, `never`) are kept out of the stopword list because they flip sentiment.
3. **TF-IDF**: 5,000 features, unigrams and bigrams, `min_df=2`. The vocabulary and IDF weights are learned on the training set only, to avoid data leakage.
4. **Split**: 80/20 stratified (11,475 train, 2,869 test), `random_state=42`.
5. **Models**: Multinomial Naive Bayes, Logistic Regression and Linear SVM. The last two use `class_weight='balanced'`.
6. **Evaluate**: accuracy, precision, recall, F1 and a confusion matrix per model.

### What TF-IDF does

TF-IDF turns each tweet into a vector with one dimension per word or word pair. A word scores high if it appears often in that tweet (term frequency) but rarely across all tweets (inverse document frequency). Common words get little weight, and distinctive words like "cancelled" or "thanks" stand out.

## Model Comparison

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---|---|---|---|
| **Linear SVM** | **0.781** | 0.720 | 0.728 | **0.723** |
| Logistic Regression | 0.765 | 0.706 | 0.750 | 0.722 |
| Naive Bayes | 0.743 | 0.780 | 0.559 | 0.604 |

Per-class F1 (recall in brackets):

| Model | Negative | Neutral | Positive |
|---|---|---|---|
| Naive Bayes | 0.838 (0.977) | 0.414 (0.290) | 0.558 (0.408) |
| Logistic Regression | 0.841 (0.786) | 0.624 (0.715) | 0.702 (0.749) |
| Linear SVM | 0.862 (0.849) | 0.610 (0.638) | 0.699 (0.696) |

![Model comparison](images/04_model_comparison.png)

![Confusion matrices](images/03_confusion_matrices.png)

**Reading the results**

- Naive Bayes follows the majority class: it finds 98% of negative tweets but only 29% of neutral and 41% of positive ones.
- Balanced class weights let Logistic Regression and Linear SVM recover the minority classes.
- The SVM and Logistic Regression differ by 0.001 macro-F1 on a single split, so treat them as a tie. Logistic Regression also gives class probabilities and interpretable word weights.
- **Neutral is the hardest class** for every model because it is the most ambiguous, even for human labellers.

## Misclassified Examples (Linear SVM)

| # | Tweet | True → Predicted | Why |
|---|---|---|---|
| 1 | *"flight 4040 atl to lga Cancelled Flightled any suggestions how to get home?"* | negative → neutral | The complaint is the situation, not the wording. It is phrased as a neutral question, and "flightled" is a rare slang word that probably isn't in the 5,000-feature vocabulary. |
| 2 | *"thanks for the info Is there a number I can call to speak to a person? It's going to take an hour to type it out"* | positive → neutral | Mixed tweet: thanks plus a request plus mild frustration. The "positive" label is debatable, so this is likely a noisy label. |
| 3 | *"the only difference being you are both responsible and in a position to do something about them. Learn from"* | negative → neutral | Cleaned down to `difference responsible position something learn`, with no sentiment words. The criticism depends on conversation context that is not in the tweet. |
| 4 | *"love being told you would issue a refund when you couldn't get us out of the way of a hurricane to have it denied"* | positive → negative | Sarcasm. The tweet is clearly negative, so the **model is arguably right and the label is wrong**. |
| 5 | *". Thanks United for the no running water and Late Flight flight from Grand Rapids to Denver"* | negative → positive | Sarcasm. "Thanks" is a strong positive cue in this dataset and outweighs the negative words. |

**Common causes:** sarcasm that a bag-of-words model cannot see, no explicit sentiment words, mixed sentiment, noisy human labels, and information lost in preprocessing (such as emoticons).

**Ideas to improve:** keep emoticons and emojis as tokens, add character n-grams for typos and slang, filter low-confidence labels using `airline_sentiment_confidence`, or fine-tune a pretrained transformer (BERT/RoBERTa) that handles context and sarcasm better.

## Conclusion and Real-World Use

Linear SVM and Logistic Regression both suit this task. Either can **triage incoming tweets for an airline's customer-care team**: send negative tweets (cancellations, lost baggage) to a priority queue, auto-acknowledge neutral queries, and flag positive tweets for thank-you replies. Aggregated by airline, route and hour, the same output can feed a live sentiment dashboard that alerts operations when negative sentiment spikes during a storm or outage.

With roughly 1 in 5 predictions wrong and neutral the weakest class, it should help human agents prioritise, not replace them.

## Tech Stack

Python, pandas, NumPy, matplotlib, seaborn, NLTK, scikit-learn, WordCloud, Jupyter Notebook.

## How to Run

```bash
pip install pandas numpy matplotlib seaborn nltk scikit-learn wordcloud jupyter
# download Tweets.csv from Kaggle and place it next to the notebook, then:
jupyter notebook DataAnalytics-L1-SentimentAnalysis.ipynb
```

NLTK resources needed: `punkt_tab`, `stopwords`, `wordnet`, `omw-1.4`.

## Repository Structure

```
├── DataAnalytics-L1-SentimentAnalysis.ipynb
├── Tweets.csv           # download from Kaggle (not included)
├── images/              # plots used in this README
└── README.md
```
