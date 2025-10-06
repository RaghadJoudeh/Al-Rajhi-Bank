import pickle
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import openai
from dotenv import load_dotenv
from flask import Flask, request, jsonify, render_template
import os

# Load environment variables
load_dotenv()
openai.api_key = os.getenv("OPENAI_API_KEY")

# Initialize Flask app
app = Flask(__name__)

# Load model and data
print("Loading model and index...")
model = SentenceTransformer('all-MiniLM-L6-v2')
index = faiss.read_index("rag_storage/faiss.index")
with open("rag_storage/data.pkl", 'rb') as f:
    data = pickle.load(f)
print(f"Loaded {len(data)} RAG entries")

# Shared message history
messages_arr = [{
    "role": "system",
    "content": (
        "You are an expert financial assistant for Al Rajhi Bank. "
        "The user will ask a question, and you are provided with relevant context from a document retrieval system. "
        "Use the provided context to answer clearly and helpfully."
    )
}]

def add_message(entity, content):
    messages_arr.append({"role": entity, "content": content})

def query_llm(query):
    print("called query llm function")
    embedding = model.encode([query])[0]
    distances, indices = index.search(np.array([embedding], dtype=np.float32), 5)

    matched_texts = []
    for idx, i in enumerate(indices[0]):
        rag_result = {}
        result = data[i]

        if result['type'] == 'table':
            rag_result['type'] = 'table'
            rag_result['title'] = result.get('title', 'Untitled Table')
            rag_result['data'] = result.get('data', {})
        elif result['type'] == 'text':
            rag_result['type'] = 'text'
            rag_result['data'] = result.get('text', '')

        rag_result['score'] = distances[0][idx]
        matched_texts.append(rag_result)

    message = f"Matched RAG Context:\n{matched_texts}\n\nQuestion:\n{query}"
    print("message " , message )
    add_message("user", message)

    response = openai.chat.completions.create(
        model="gpt-4o",
        messages=messages_arr
    )

 

    assistant_response = response.choices[0].message.content
    print("assistant response" , assistant_response)
    add_message("assistant", assistant_response)

    return assistant_response

# === Routes ===

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    print("called chat endpoint")
    data = request.get_json()
    query = data.get("message")
    print("got the query" , query)
    if not query:
        return jsonify({"error": "No query provided"}), 400

    try:
        response = query_llm(query)
        return jsonify({"response": response})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# === Run Server ===
if __name__ == "__main__":
    app.run(debug=True)
