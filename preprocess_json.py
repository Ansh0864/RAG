import os
import json
import pandas as pd
import joblib
from sentence_transformers import SentenceTransformer

print("Downloading/Loading the embedding model... (This might take a minute)")
embedder = SentenceTransformer("BAAI/bge-m3")

jsons = os.listdir("jsons")  # Make sure the 'jsons' folder exists and has your files
my_dicts = []
chunk_id = 0

for json_file in jsons:
    if not json_file.endswith('.json'):
        continue
        
    with open(f"jsons/{json_file}", "r", encoding="utf-8") as f:
        content = json.load(f)
        
    print(f"Creating Embeddings for {json_file}")
    
    # Get all text chunks
    texts = [c['text'] for c in content['chunks']]
    
    # Generate embeddings
    embeddings = embedder.encode(texts)
       
    for i, chunk in enumerate(content['chunks']):
        chunk['chunk_id'] = chunk_id
        chunk['embedding'] = embeddings[i]
        chunk_id += 1
        my_dicts.append(chunk) 

df = pd.DataFrame.from_records(my_dicts)

# Save this dataframe
joblib.dump(df, 'embeddings.joblib')
print("✅ Successfully created embeddings.joblib!")