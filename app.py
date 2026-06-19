from flask import Flask, render_template, request, jsonify
from sklearn.feature_extraction.text import TfidfVectorizer  # type: ignore
from sklearn.naive_bayes import MultinomialNB  # type: ignore
import numpy as np

app = Flask(__name__)

training_sentences = [
    "I forgot my password", "How do i reset my password?", "Cannot log in",
    "where is my order?", "Track my shippment", "Has my package shipped?",
    "I want a refund", "Give me a refund", "Return policy",
    "Talk to a human", "Customer Support please", "I need real help"
]

training_labels = [
    "password_reset", "password_reset", "password_reset",
    "order_tracking", "order_tracking", "order_tracking",
    "refund_request", "refund_request", "refund_request",
    "human_support", "human_support", "human_support"
]

vectorizer = TfidfVectorizer()
x_train = vectorizer.fit_transform(training_sentences)

model = MultinomialNB()
model.fit(x_train, training_labels)

responses = {
    "password_reset": "To reset your password, please visit your account settings and click on 'Forgot Password'.",
    "order_tracking": "You can track your order using the tracking link sent to your registered email address.",
    "refund_request": "I can help with that. Please provide your order number and reason for the refund.",
    "human_support": "Connecting you to a human support agent. Please wait..."
}


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/chat', methods=['POST'])
def chat():
    user_message = request.json.get('message', '')

    if not user_message:
        return jsonify({"response": "I didn't catch that. Could you please repeat?"})

    x_test = vectorizer.transform([user_message])
    intent = model.predict(x_test)[0]
    probs = model.predict_proba(x_test)[0]
    max_prob = float(np.max(probs))  # cast to native float so jsonify can serialize it

    if max_prob < 0.25:
        reply = "I'm still learning! Could you rephrase that, or would you like to talk to a human support agent?"
    else:
        reply = responses.get(intent, "How can I assist you today?")

    return jsonify({"response": reply, "intent": intent, "confidence": max_prob})


if __name__ == '__main__':
    app.run(debug=True)