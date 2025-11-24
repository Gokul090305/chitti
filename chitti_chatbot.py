import streamlit as st
from transformers import pipeline
from sentence_transformers import SentenceTransformer, util
import torch

# --------------------------
# Setup Models (Hugging Face, free)
qa_pipeline = pipeline("question-answering", model="distilbert-base-uncased-distilled-squad")
embedder = SentenceTransformer("all-MiniLM-L6-v2")

# --------------------------
# Knowledge base (can be expanded)
docs = {
    "product_info": "Panthr is Chitti Motors' flagship e-cycle. It offers a 40 km range, 3-4 hour charging time, and a detachable lithium-ion battery.",
    "pricing_query": "Panthr is priced between ₹26,998 and ₹29,998 depending on the model and battery configuration.",
    "dealership_req": "To become a dealer, please fill out the dealer inquiry form on our site or contact dealership@chittimotors.com.",
    "service_query": "For service bookings, contact support@chittimotors.com or call 1800-123-CHITTI.",
    "warranty": "Panthr includes a 12-month warranty for the motor and 6-months for the battery.",
    "delivery": "Delivery takes 5-7 business days across India with real-time tracking after dispatch.",
    "fallback": "Let me connect you with a human agent. Please fill this short form to request a callback."
}
intent_embeddings = {k: embedder.encode(v, convert_to_tensor=True) for k, v in docs.items()}

# --------------------------
# Intent classification
def classify_intent(user_input):
    greetings = ["hi", "hello", "hey", "good morning", "good evening"]
    if user_input.strip().lower() in greetings:
        return "greeting"

    keywords = {
        "product_info": ["panthr", "features", "specs", "bike", "range"],
        "pricing_query": ["price", "cost", "rate", "how much"],
        "dealership_req": ["dealer", "distributor", "partner", "near me"],
        "service_query": ["service", "repair", "fix", "issue"],
        "warranty": ["warranty", "guarantee", "validity"],
        "delivery": ["delivery", "shipping", "dispatch", "arrive"],
        "fallback": ["talk to", "not working", "bad", "human"]
    }

    lowered = user_input.lower()
    for intent, kw_list in keywords.items():
        if any(kw in lowered for kw in kw_list):
            return intent

    # Semantic fallback
    query_emb = embedder.encode(user_input, convert_to_tensor=True)
    scores = {intent: util.cos_sim(query_emb, emb)[0][0].item() for intent, emb in intent_embeddings.items()}
    best_match = max(scores, key=scores.get)
    return best_match if scores[best_match] > 0.5 else "fallback"

# --------------------------
# App setup
st.set_page_config("Chitti Motors Chatbot", "🛵")
st.title("🤖 Chitti Motors Chatbot")
st.caption("Ask me anything about Panthr, pricing, service, or becoming a dealer!")

# Chat state
if 'chat' not in st.session_state:
    st.session_state.chat = []

# User input
user_input = st.chat_input("Ask something about Chitti Motors...")

# Google Form URL for fallback
form_url = "https://forms.gle/your_actual_form_link"  # 🔁 Replace with your Google Form URL

# --------------------------
# Chat Logic
if user_input:
    intent = classify_intent(user_input)
    response = ""

    if intent == "greeting":
        response = "Hello! 👋 How can I assist you today?"
    elif any(x in user_input.lower() for x in ["not helpful", "angry", "complaint", "bad", "useless"]):
        intent = "fallback"
        response = docs["fallback"]
    elif intent == "fallback":
        response = docs["fallback"] + f"\n\n📞 [Fill Callback Form Here]({form_url})"
    else:
        context = docs[intent]
        response = qa_pipeline(question=user_input, context=context)["answer"]

    st.session_state.chat.append(("user", user_input))
    st.session_state.chat.append(("bot", response))

# --------------------------
# Show chat history
for role, msg in st.session_state.chat:
    with st.chat_message("assistant" if role == "bot" else "user"):
        st.markdown(msg)

# --------------------------
# Quick reply buttons
st.divider()
st.markdown("💡 Quick Help:")

cols = st.columns(4)
quick_messages = {
    "📦 Product": "Tell me about Panthr.",
    "💰 Pricing": "How much does Panthr cost?",
    "🧰 Service": "How do I book service?",
    "🙋 Talk to Agent": "I want to talk to a human."
}

for i, (label, message) in enumerate(quick_messages.items()):
    with cols[i]:
        if st.button(label):
            st.session_state.chat.append(("user", message))
            intent = classify_intent(message)

            if intent == "greeting":
                response = "Hi there! How can I help you today?"
            elif intent == "fallback":
                response = docs["fallback"] + f"\n\n📞 [Fill Callback Form Here]({form_url})"
            else:
                context = docs[intent]
                response = qa_pipeline(question=message, context=context)["answer"]

            st.session_state.chat.append(("bot", response))
            st.rerun()
