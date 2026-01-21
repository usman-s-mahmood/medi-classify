import os
import cohere
from flask import Flask, render_template, request, jsonify
from decouple import config

app = Flask(__name__)

# Ensure .env has COHERE_API_KEY=...
COHERE_API_KEY = config('COHERE_API_KEY')

if not COHERE_API_KEY:
    print("WARNING: API Key missing. Chatbot will fail if used.")
else:
    co = cohere.Client(COHERE_API_KEY)


SYSTEM_PREAMBLE = """
You are Dr. AI, an expert assistant for a final year project: "Healthcare Disease Classification: LSTM vs BERT".
- Dataset: Kaggle Healthcare Symptoms-Disease.
- LSTM Accuracy: ~82%.
- BERT Accuracy: ~91%.
- Conclusion: BERT is better.
- Inshrah Alam Developed you
Keep answers short and professional.
"""

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/features')
def features():
    return render_template('features.html')

@app.route('/chat')
def chat_page():
    return render_template('chat.html')


@app.route('/api/chat', methods=['POST'])
def chat_api():
    user_msg = request.json.get('message')
    if not user_msg:
        return jsonify({"response": "Please type a message."})

    try:
        response = co.chat(
            message=user_msg,
            preamble=SYSTEM_PREAMBLE,
            model="command-a-03-2025", 
            temperature=0.3
        )
        return jsonify({"response": response.text})

    except Exception as e:
        print(f"API CRASH: {e}") 
        return jsonify({"response": f"API ERROR: {str(e)}"})

if __name__ == '__main__':
    app.run(debug=True, port=5000)