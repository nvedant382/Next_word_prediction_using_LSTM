import streamlit as st
import numpy as np
import pickle
import re
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# model = load_model('next_word_lstm.keras')
improved_model = load_model('improved_next_word_lstm.keras')

# with open('tokenizer.pickle','rb') as file:
#     tokenizer = pickle.load(file)

with open('improved_tokenizer.pickle','rb') as file:
    improved_tokenizer  = pickle.load(file)
 
def predict_next_word(model,tokenizer,text,max_sequence_len):
    cleaned_text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    cleaned_text = re.sub(r'\s+', ' ', cleaned_text).strip()
    token_list = tokenizer.texts_to_sequences([cleaned_text])[0]

    if len(token_list) >= max_sequence_len:
        token_list = token_list[-(max_sequence_len-1):]

    token_list = pad_sequences([token_list],maxlen=max_sequence_len-1,padding='pre')
    predicted = model.predict(token_list,verbose=0)
    predicted_word_index = np.argmax(predicted)

    for word,index in tokenizer.word_index.items():
        if index == predicted_word_index:
            return word
    return None

st.write("Next Prediction Using Long Short Term Memory")

input_text = st.text_input("Enter the sequence of words: ","To be or not to be")

if st.button("Predict next word"):
    max_seqeunce_len = improved_model.input_shape[1] + 1
    next_word = predict_next_word(improved_model,improved_tokenizer,input_text,max_seqeunce_len)
    st.write(f"Next Word: {next_word}")




































