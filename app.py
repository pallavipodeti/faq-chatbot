import re
from dataclasses import dataclass

import streamlit as st
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass(frozen=True)
class FAQ:
    question: str
    answer: str
    intent: str


FAQS = [
    FAQ(
        question="What are the admission requirements?",
        answer=(
            "Applicants usually need a completed application form, academic transcripts, "
            "valid ID proof, entrance exam score if required, and any program-specific documents."
        ),
        intent="requirements",
    ),
    FAQ(
        question="How can I apply for admission?",
        answer=(
            "You can apply online through the college admission portal. Create an account, "
            "fill in your details, upload documents, choose your program, and submit the application fee."
        ),
        intent="application_process",
    ),
    FAQ(
        question="What is the last date to apply?",
        answer=(
            "The application deadline depends on the program and admission cycle. "
            "Please check the official admission notice or contact the admission office for the current deadline."
        ),
        intent="deadline",
    ),
    FAQ(
        question="Is there an entrance exam for admission?",
        answer=(
            "Some programs require an entrance exam, while others admit students based on academic merit. "
            "Check the program details before applying."
        ),
        intent="entrance_exam",
    ),
    FAQ(
        question="What documents are required for admission?",
        answer=(
            "Commonly required documents include mark sheets, transfer certificate, migration certificate, "
            "ID proof, passport-size photos, category certificate if applicable, and entrance exam scorecard if needed."
        ),
        intent="documents",
    ),
    FAQ(
        question="How much is the application fee?",
        answer=(
            "The application fee varies by program. The exact fee is shown on the admission portal "
            "before final submission."
        ),
        intent="fees",
    ),
    FAQ(
        question="Can I apply for more than one course?",
        answer=(
            "Yes, many colleges allow students to apply for multiple courses. You may need to submit "
            "separate preferences or separate applications depending on college rules."
        ),
        intent="multiple_courses",
    ),
    FAQ(
        question="How will I know if I am selected?",
        answer=(
            "Selected candidates are usually notified through the admission portal, email, SMS, "
            "or merit list published by the college."
        ),
        intent="selection_status",
    ),
    FAQ(
        question="Is hostel facility available?",
        answer=(
            "Hostel facilities may be available for eligible students. Availability depends on seat capacity "
            "and college hostel rules."
        ),
        intent="hostel",
    ),
    FAQ(
        question="Are scholarships available?",
        answer=(
            "Scholarships may be available based on merit, financial need, government schemes, or category-based eligibility. "
            "Students should contact the scholarship or admission office for details."
        ),
        intent="scholarships",
    ),
    FAQ(
        question="Can I edit my application after submission?",
        answer=(
            "Some colleges allow corrections during a specific correction window. After that, changes may require "
            "approval from the admission office."
        ),
        intent="edit_application",
    ),
    FAQ(
        question="Who can I contact for admission help?",
        answer=(
            "You can contact the admission office by phone, email, or by visiting the campus help desk during working hours."
        ),
        intent="contact",
    ),
]


STOP_WORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "can",
    "do",
    "for",
    "from",
    "how",
    "i",
    "in",
    "is",
    "it",
    "my",
    "of",
    "on",
    "or",
    "the",
    "to",
    "what",
    "when",
    "where",
    "who",
    "will",
    "with",
}


stemmer = PorterStemmer()


def tokenize(text: str) -> list[str]:
    """Tokenize, clean, remove stop words, and stem user/FAQ text."""
    words = re.findall(r"[a-zA-Z0-9]+", text.lower())
    return [stemmer.stem(word) for word in words if word not in STOP_WORDS]


def preprocess(text: str) -> str:
    return " ".join(tokenize(text))


@st.cache_resource
def build_matcher():
    processed_questions = [preprocess(faq.question) for faq in FAQS]
    vectorizer = TfidfVectorizer()
    faq_vectors = vectorizer.fit_transform(processed_questions)
    return vectorizer, faq_vectors


def find_best_faq(user_question: str) -> tuple[FAQ | None, float]:
    vectorizer, faq_vectors = build_matcher()
    processed_user_question = preprocess(user_question)

    if not processed_user_question:
        return None, 0.0

    user_vector = vectorizer.transform([processed_user_question])
    similarity_scores = cosine_similarity(user_vector, faq_vectors)[0]
    best_index = int(similarity_scores.argmax())
    best_score = float(similarity_scores[best_index])

    if best_score < 0.18:
        return None, best_score

    return FAQS[best_index], best_score


def add_message(role: str, content: str, score: float | None = None, intent: str | None = None):
    st.session_state.messages.append(
        {
            "role": role,
            "content": content,
            "score": score,
            "intent": intent,
        }
    )


def answer_user_question(user_question: str):
    add_message("user", user_question)
    matched_faq, score = find_best_faq(user_question)

    if matched_faq is None:
        add_message(
            "assistant",
            "Sorry, I could not find a matching admission FAQ. Try asking about documents, fees, deadlines, entrance exams, scholarships, hostel, or application status.",
            score,
            None,
        )
        return

    add_message("assistant", matched_faq.answer, score, matched_faq.intent)


st.set_page_config(
    page_title="College Admission FAQ Chatbot",
    layout="centered",
)

st.markdown(
    """
    <style>
      .main .block-container {
        max-width: 860px;
        padding-top: 2rem;
      }
      [data-testid="stChatMessage"] {
        border-radius: 8px;
      }
      .faq-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
        gap: 0.5rem;
        margin-bottom: 1rem;
      }
      .metric-note {
        color: #64748b;
        font-size: 0.82rem;
        margin-top: -0.6rem;
        margin-bottom: 1rem;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("College Admission FAQ Chatbot")

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Hello! Ask me anything about college admissions.",
            "score": None,
            "intent": None,
        }
    ]

with st.sidebar:
    st.header("FAQ Dataset")
    st.write(f"{len(FAQS)} college admission FAQs loaded.")
    st.write("Matching method: TF-IDF + cosine similarity")
    st.write("NLP steps: clean, tokenize, remove stop words, stem")

    if st.button("Clear chat"):
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": "Hello! Ask me anything about college admissions.",
                "score": None,
                "intent": None,
            }
        ]
        st.rerun()

st.subheader("Try a sample question")
sample_questions = [
    "What documents are needed?",
    "How do I apply?",
    "Is there an entrance test?",
    "Are scholarships available?",
]

cols = st.columns(2)
for index, sample in enumerate(sample_questions):
    if cols[index % 2].button(sample, use_container_width=True):
        answer_user_question(sample)
        st.rerun()

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

user_prompt = st.chat_input("Ask an admission question...")

if user_prompt:
    answer_user_question(user_prompt)
    st.rerun()
