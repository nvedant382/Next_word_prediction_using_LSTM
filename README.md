# Next_word_prediction_using_LSTM

# Next Word Prediction with LSTM

Predicts the next word of a phrase, trained on Shakespeare's plays
(NLTK Gutenberg corpus).

## What it covers
- Text tokenization, n-gram sequences and padding
- LSTM and Bidirectional LSTM models
- Early stopping and learning rate reduction
- Streamlit app for live predictions

## Run
    pip install streamlit tensorflow numpy
    streamlit run app.py

## Limitations
Accuracy is low and predictions are often wrong. The dataset is small
for the vocabulary size, so the models overfit early. This is a learning
project on sequence modelling.
