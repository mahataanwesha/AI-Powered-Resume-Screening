# AI-Powered Resume Screening & Candidate Ranking System

A Python-based tool that automatically screens resumes against a job description using NLP and Machine Learning techniques. It ranks candidates based on content similarity and skill matching.

## 🚀 Features

- **Text Extraction**: Support for PDF and TXT files.
- **NLP Preprocessing**: Tokenization, lemmatization, and stopword removal.
- **Skill Extraction**: Identifies technical skills from a predefined database.
- **Ranking Engine**:
  - **TF-IDF & Cosine Similarity**: Measures semantic similarity between JD and Resume.
  - **Skill Matching**: Calculates the percentage of required skills found.
- **Interactive UI**: Built with Streamlit for easy uploading and visualization.

## 📂 Project Structure

```
PROJECT 3/
├── app.py                  # Main Streamlit application
├── requirements.txt        # Python dependencies
├── src/
│   ├── __init__.py
│   ├── extraction.py       # File reading (PDF/TXT)
│   ├── preprocessing.py    # Cleaning, lemmatizing, skill extraction
│   └── ranker.py           # Vectorization, similarity calculation, ranking
└── README.md
```

## 🛠️ Installation

1.  **Prerequisites**: Python 3.8+ installed.

2.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

3.  **Download NLP Models**:
    The system uses NLTK and Spacy. You may need to run this command once:
    ```bash
    python -m spacy download en_core_web_sm
    ```
    (Note: The code attempts to download NLTK data automatically).

## ▶️ Usage

1.  **Run the App**:
    ```bash
    streamlit run app.py
    ```

2.  **Workflow**:
    - **Step 1**: Paste the Job Description (JD) text or upload a JD document in the sidebar.
    - **Step 2**: specific Upload one or more resumes (PDF or TXT) in the main area.
    - **Step 3**: Click "Analyze & Rank Candidates".
    - **Step 4**: View the ranked table and select specific candidates for a detailed breakdown of matched/missing skills.

## ⚙️ How It Works

1.  **Ingestion**: Extracts raw text from uploaded files using `PyPDF2` (for PDFs) or file reading (for TXT).
2.  **Cleaning**: Lowercases text, removes special characters, and lemmatizes words to their base form.
3.  **Vectorization**: Uses **TF-IDF (Term Frequency-Inverse Document Frequency)** to convert text into numerical vectors.
4.  **Similarity**: Computes **Cosine Similarity** between the JD vector and each resume vector.
5.  **Scoring**:
    - `Final Score` = `0.7 * Similarity Score` + `0.3 * Skill Match Score`
    - (Weights can be adjusted in `src/ranker.py`)

## 🔮 Future Enhancements

- **Deep Learning Embeddings**: Replace TF-IDF with BERT or SBERT for better semantic understanding.
- **Named Entity Recognition (NER)**: Use a trained NER model to extract entities like Name, Email, University, etc.
- **Experience Calculation**: Parse dates to calculate total years of experience.
- **Database Integration**: Save profiles to a database (SQL/NoSQL).
