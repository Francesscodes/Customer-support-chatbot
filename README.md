AI Customer Support Agent

A lightweight AI-powered customer support chatbot built with Flask and scikit-learn. It classifies incoming user messages into support intents (password reset, order tracking, refund requests, human support) and replies with a relevant canned response.

Features

- Simple web chat interface (HTML + Tailwind CSS)
- Intent classification using TF-IDF + Multinomial Naive Bayes
- Confidence-based fallback — low-confidence messages are routed to a "rephrase or talk to a human" prompt instead of a wrong guess
- Lightweight, no external API calls or paid services required

Tech Stack

- **Backend:** Python, Flask
- **Machine Learning:** scikit-learn (`TfidfVectorizer`, `MultinomialNB`), NumPy
- **Frontend:** HTML, Tailwind CSS (via CDN), vanilla JavaScript

Project Structure

```
Customer Support/
├── app.py                 # Flask app + intent classification model
├── templates/
│   └── index.html         # Chat UI
├── requirements.txt       # Python dependencies
└── README.md
```

Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/Francesscodes/customer-support-chatbot.git
   cd customer-support-chatbot
   ```

2. **Create and activate a virtual environment**
   ```bash
   python -m venv .venv
   ```
   - Windows (PowerShell):
     ```powershell
     .\.venv\Scripts\Activate.ps1
     ```
   - macOS/Linux:
     ```bash
     source .venv/bin/activate
     ```

3. **Install dependencies**
   ```bash
   pip install flask scikit-learn numpy
   ```

4. **Run the app**
   ```bash
   python app.py
   ```

5. Open your browser to `http://127.0.0.1:5000`

How It Works

1. The user types a message in the chat UI.
2. The frontend sends a `POST` request to `/api/chat` with the message.
3. The backend vectorizes the message with TF-IDF and classifies it using a Naive Bayes model trained on a small set of example phrases per intent.
4. If the model's confidence is below `0.25`, the bot asks the user to rephrase or offers to connect them to a human agent. Otherwise, it returns the matching canned response.

Supported Intents

| Intent | Example phrases |
|---|---|
| `password_reset` | "I forgot my password", "How do I reset my password?" |
| `order_tracking` | "Where is my order?", "Track my shipment" |
| `refund_request` | "I want a refund", "Return policy" |
| `human_support` | "Talk to a human", "I need real help" |

Known Limitations

- Trained on a very small dataset (12 example sentences) — accuracy will be limited outside of close phrasing matches. Expanding `training_sentences` and `training_labels` in `app.py` will improve coverage.
- Currently uses canned responses rather than dynamic/generated replies.
- No persistence — conversation history is not saved between sessions.

Roadmap Ideas

- Expand training data for better intent coverage
- Add conversation history / session persistence
- Connect refund/order intents to real backend systems
- Add typing indicators and improved chat UX

License

MIT (or update to your preferred license)
