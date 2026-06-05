# College Admission FAQ Chatbot

This is a full running FAQ chatbot app for college admission queries.

## Features

- Collects college admission FAQs with questions and answers
- Preprocesses text using NLP techniques:
  - lowercase conversion
  - tokenization
  - punctuation cleaning
  - stop word removal
  - stemming with NLTK
- Matches user questions with the most similar FAQ
- Uses TF-IDF vectorization and cosine similarity
- Displays the best matching answer in a simple chat UI
- Shows matched intent and similarity score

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

Then open the local URL shown in the terminal.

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
2. Each FAQ question is preprocessed using NLP.
3. The processed FAQ questions are converted into TF-IDF vectors.
4. The user question is also preprocessed and vectorized.
5. Cosine similarity compares the user question with all FAQ questions.
6. The chatbot returns the answer for the most similar FAQ.
