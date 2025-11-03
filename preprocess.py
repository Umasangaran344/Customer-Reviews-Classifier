import pandas as pd
import numpy as np
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.model_selection import train_test_split

def preprocess_data(df):
    tokenizer = Tokenizer(num_words=5000, oov_token="<OOV>")
    tokenizer.fit_on_texts(df['cleaned_review'])

    sequences = tokenizer.texts_to_sequences(df['cleaned_review'])
    max_length = 100
    padded_sequences = pad_sequences(sequences, maxlen=max_length, padding='post', truncating='post')

    sentiment_map = {'positive': 1, 'negative': 0, 'neutral': 2}
    df['sentiment_encoded'] = df['sentiment'].map(sentiment_map)

    X = padded_sequences
    y = df['sentiment_encoded'].values
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    return X_train, X_test, y_train, y_test, tokenizer, max_length, sentiment_map
