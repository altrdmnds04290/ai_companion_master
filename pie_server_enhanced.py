import os
import subprocess
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import chromadb

app = Flask(__name__, static_folder='static')
CORS(app)

# --- CONFIGURATION ---
LLAMA_PATH = "./llama.cpp/main"
MODEL_PATH = "./models/model.gguf"

# Smart Memory (RAG)
db = chromadb.PersistentClient(path="./memory")
collection = db.get_or_create_collection("shadow_memory")

@app.route('/')
def index():
    return send_from_directory(app.static_folder, 'index.html')

@app.route('/<path:path>')
def static_proxy(path):
    return send_from_directory(app.static_folder, path)

@app.route('/chat', methods=['POST'])
def chat():
    data = request.json
    user_input = data.get("prompt", "")
    
    # 1. SMART SEARCH (RAG)
    results = collection.query(query_texts=[user_input], n_results=3)
    context = " ".join(results['documents'][0]) if results['documents'] else ""

    # 2. PERSONA
    persona = "You are a highly intelligent goth AI. Context: " + context
    full_prompt = f"### System: {persona}\n### User: {user_input}\n### Assistant:"

    # 3. GENERATION
    try:
        process = subprocess.run(
            [LLAMA_PATH, "-m", MODEL_PATH, "-p", full_prompt, "--temp", "0.7", "-n", "256", "--quiet"],
            capture_output=True, text=True
        )
        ai_response = process.stdout.split("### Assistant:")[-1].strip()
    except:
        ai_response = "System Error: Ensure model.gguf is in the /models folder."

    # 4. REMEMBER
    collection.add(documents=[user_input], ids=[str(os.urandom(4).hex())])
    
    return jsonify({"response": ai_response})

# Multimedia Generation Hook
@app.route('/generate-media', methods=['POST'])
def generate_media():
    return jsonify({"status": "Generating...", "url": "/static/loading.gif"})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
