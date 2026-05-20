import streamlit as st
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import os
import json
from groq import Groq
from sentence_transformers import SentenceTransformer

# Initialize Groq client using Streamlit Secrets
client = Groq(api_key=st.secrets["GROQ_API_KEY"])

@st.cache_resource
def load_embedder():
    return SentenceTransformer("BAAI/bge-m3")

embedder = load_embedder()

@st.cache_data
def load_and_process_data():
    jsons_dir = "jsons"
    my_dicts = []
    chunk_id = 0
    
    # Ensure the jsons directory exists to prevent crashes
    if not os.path.exists(jsons_dir):
        return pd.DataFrame()
        
    jsons = os.listdir(jsons_dir)
    
    for json_file in jsons:
        if not json_file.endswith('.json'):
            continue
        with open(f"{jsons_dir}/{json_file}", "r", encoding="utf-8") as f:
            content = json.load(f)
        
        texts = [c['text'] for c in content['chunks']]
        embeddings = embedder.encode(texts)
        
        for i, chunk in enumerate(content['chunks']):
            chunk['chunk_id'] = chunk_id
            chunk['embedding'] = embeddings[i]
            chunk_id += 1
            my_dicts.append(chunk) 
            
    df = pd.DataFrame.from_records(my_dicts)
    return df

# Load the data into memory (cached so it only happens once)
with st.spinner("Loading course data... (This might take a minute on first boot)"):
    df = load_and_process_data()

def create_embedding(text):
    return embedder.encode([text])[0]

def inference(prompt):
    completion = client.chat.completions.create(
        model="llama3-8b-8192",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7,
        stream=False
    )
    return completion.choices[0].message.content

# Streamlit UI
st.title("Sigma Web Dev Assistant")

if df.empty:
    st.error("No JSON files found! Make sure your 'jsons' folder is uploaded to GitHub.")
else:
    incoming_query = st.text_input("Ask a Question:")

    if st.button("Submit") and incoming_query:
        with st.spinner("Searching and generating response..."):
            question_embedding = create_embedding(incoming_query)
            
            similarities = cosine_similarity(np.vstack(df['embedding']), [question_embedding]).flatten()
            top_results = 5
            max_indx = similarities.argsort()[::-1][0:top_results]
            new_df = df.loc[max_indx] 
            
            prompt = f'''I am teaching web development in my Sigma web development course. Here are video subtitle chunks containing video title, video number, start time in seconds, end time in seconds, the text at that time:

            {new_df[["title", "number", "start", "end", "text"]].to_json(orient="records")}
            ---------------------------------
            "{incoming_query}"
            User asked this question related to the video chunks, you have to answer in a human way (dont mention the above format, its just for you) where and how much content is taught in which video (in which video and at what timestamp) and guide the user to go to that particular video. If user asks unrelated question, tell him that you can only answer questions related to the course
            '''
            
            response = inference(prompt)
            st.write(response)