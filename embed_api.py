# embed_api.py
from flask import Flask, request, jsonify
from sentence_transformers import SentenceTransformer

# Load the model once when the server starts
print("Loading embedding model...")
model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
print("✅ Model loaded successfully.")

app = Flask(__name__)

@app.route('/embed', methods=['POST'])
def embed():
    try:
        data = request.get_json()
        text = data['text']
        embedding = model.encode(text).tolist() # Encode and convert to list
        return jsonify({'embedding': embedding})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5000)