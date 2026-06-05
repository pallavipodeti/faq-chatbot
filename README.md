# College Admission FAQ Chatbot

College Admission FAQ Chatbot is an interactive NLP-based app that answers student admission queries instantly. It uses NLTK preprocessing, TF-IDF, and cosine similarity to match questions with the best FAQ answer, offering quick help on documents, fees, deadlines, exams, scholarships, hostel facilities, selection status, and more.

## Features

- College admission FAQ dataset with questions and answers
- NLP preprocessing with NLTK:
  - lowercase conversion
  - tokenization
  - punctuation cleaning
  - stop word removal
  - stemming
- FAQ matching using TF-IDF vectorization
- Cosine similarity for best-answer selection
- Clean Streamlit chat interface
- Sample admission questions for quick testing

## Project Files

- `app.py` - main Streamlit chatbot app
- `requirements.txt` - required Python packages
- `README.md` - setup and usage instructions

## Install Requirements

```bash
pip install -r requirements.txt
```

## Run the App

```bash
streamlit run app.py
```

Then open the local URL shown in the terminal, usually:

```text
http://localhost:8501
```

## Example Questions

- What documents are required for admission?
- How can I apply for admission?
- What is the last date to apply?
- Is there an entrance exam?
- Are scholarships available?
- Is hostel facility available?
- How will I know if I am selected?

## How It Works

1. The app stores predefined college admission FAQs.
2. FAQ questions and user questions are cleaned and tokenized.
3. Stop words are removed and words are stemmed using NLTK.
4. Processed FAQ questions are converted into TF-IDF vectors.
5. The user question is vectorized with the same TF-IDF model.
6. Cosine similarity compares the user question with all stored FAQs.
7. The chatbot returns the answer for the most similar FAQ.
