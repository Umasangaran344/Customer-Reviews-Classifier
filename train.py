from src.preprocess import preprocess_data
from src.model_build import create_lstm_model
import pandas as pd
import os

def train_model():
    df = pd.read_csv("data/reviews.csv")
    X_train, X_test, y_train, y_test, tokenizer, max_length, sentiment_map = preprocess_data(df)

    vocab_size = len(tokenizer.word_index) + 1
    embedding_dim = 128
    num_classes = len(sentiment_map)

    model = create_lstm_model(vocab_size, embedding_dim, max_length, num_classes)
    model.fit(X_train, y_train, epochs=5, batch_size=32, validation_data=(X_test, y_test))

    os.makedirs("saved_models", exist_ok=True)
    model.save("saved_models/sentiment_lstm_model.h5")

if __name__ == "__main__":
    train_model()
