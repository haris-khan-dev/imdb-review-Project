# IMDB Movie Review Sentiment Analysis

This project demonstrates sentiment analysis on the IMDB Movie Review dataset using Python, NLTK, spaCy, and scikit-learn. It preprocesses text data, trains a logistic regression classifier, and evaluates its performance.

## Features

- Cleans and preprocesses movie reviews (removes HTML, lowercases, removes punctuation/numbers, tokenizes, removes stopwords, lemmatizes)
- Converts text to TF-IDF features
- Trains a logistic regression model to classify reviews as positive or negative
- Predicts sentiment for new reviews
- Evaluates model accuracy and displays a confusion matrix

## Requirements

- Python 3.7+
- pandas
- numpy
- scikit-learn
- nltk
- spacy
- matplotlib
- seaborn

## Setup

1. **Clone the repository and navigate to the project folder:**
   ```sh
   git clone <repo-url>
   cd imdb_movie_review
   ```

2. **Create and activate a virtual environment (recommended):**
   ```sh
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. **Install dependencies:**
   ```sh
   pip install -r requirements.txt
   ```

4. **Download NLTK and spaCy resources (the script does this automatically):**
   - NLTK: `stopwords`, `punkt`, `punkt_tab`
   - spaCy: `en_core_web_sm`

5. **Place the IMDB dataset CSV file in the project folder.**
   - The file should be named `IMDB Dataset.csv`.

## Usage

Run the main script:

```sh
python main.py
```

- The script will preprocess the data, train the model, and print evaluation metrics.
- It will also save a confusion matrix plot as `confusion_matrix.png`.

## Example Output

```
First 5 rows of the dataset:
...
Model training complete!
Review: 'This
