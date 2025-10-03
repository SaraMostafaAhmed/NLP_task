
# Install required packages
from flask import Flask, request, jsonify
from pyngrok import ngrok
import joblib

# Load your trained model
pipeline = joblib.load("sentiment_model.pkl")

# Initialize Flask app
app = Flask(__name__)

# Start ngrok tunnel
public_url = ngrok.connect(5000)
print("Ngrok tunnel URL:", public_url)

# Home route (optional)
@app.route("/")
def home():
    return "Flask Sentiment API is running! Use POST /predict"

# Prediction route
@app.route("/predict", methods=["POST"])
def predict_sentiment():
    data = request.json
    if not data or "tweet" not in data:
        return jsonify({"error": "No tweet provided"}), 400
    
    # Make prediction
    prediction = pipeline.predict([data["tweet"]])[0]
    return jsonify({
        "tweet": data["tweet"],
        "predicted_sentiment": prediction
    })

# Run Flask app
if __name__ == "__main__":
    app.run(port=5000)
