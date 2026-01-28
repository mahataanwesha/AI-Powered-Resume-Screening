import re
import spacy
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import string

# Ensure resources are downloaded
try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('corpora/stopwords')
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('punkt')
    nltk.download('stopwords')
    nltk.download('wordnet')
    nltk.download('omw-1.4')
    nltk.download('punkt_tab')

# Load Spacy model
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    print("Spacy model 'en_core_web_sm' not found. Please run: python -m spacy download en_core_web_sm")
    # Fallback if model isn't loaded, though functionality will be limited
    nlp = None

def clean_text(text):
    """
    Cleans text: lowercase, remove special characters, remove stopwords, lemmatize.
    """
    if not text:
        return ""
    
    # 1. Lowercase
    text = text.lower()
    
    # 2. Remove punctuation and special characters (keep alphanumerics and some common separators)
    text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)
    
    # 3. Tokenize
    tokens = text.split()
    
    # 4. Remove stopwords
    stop_words = set(stopwords.words('english'))
    tokens = [word for word in tokens if word not in stop_words]
    
    # 5. Lemmatization
    lemmatizer = WordNetLemmatizer()
    tokens = [lemmatizer.lemmatize(word) for word in tokens]
    
    return " ".join(tokens)

def extract_skills(text, skill_db=None):
    """
    Extracts skills from text based on a predefined database of skills.
    If skill_db is None, uses a default tech stack list.
    """
    if skill_db is None:
        # A small default list for demonstration
        skill_db = {
            "python", "java", "c++", "c#", "javascript", "typescript", "html", "css", "react", "angular", "vue",
            "node.js", "django", "flask", "fastapi", "sql", "postgresql", "mysql", "mongodb", "aws", "azure", "gcp",
            "docker", "kubernetes", "git", "machine learning", "deep learning", "nlp", "tensorflow", "pytorch",
            "scikit-learn", "pandas", "numpy", "data analysis", "communication", "leadership", "teamwork", 
            "problem solving", "agile", "scrum", "devops", "ci/cd"
        }
    
    found_skills = set()
    processed_text = clean_text(text) # Use cleaned text for matching
    
    # Simple N-gram or word matching (simplified for this demo)
    # Ideally should handle multi-word skills like "machine learning" better before tokenization in clean_text
    # But checking presence in the original lowercased string is often effective for exact matches
    text_lower = text.lower()
    
    for skill in skill_db:
        # Check matching (naive approach)
        # Using regex word boundary to avoid partial matches (e.g., 'java' in 'javascript')
        pattern = r'\b' + re.escape(skill) + r'\b'
        if re.search(pattern, text_lower):
            found_skills.add(skill)
            
    return list(found_skills)

def extract_sections(text):
    """
    Attempt to extract segments for Experience, Education, Skills using regex heuristics.
    Returns a dict with section content.
    """
    sections = {
        "Experience": "",
        "Education": "",
        "Skills": "",
        "Projects": ""
    }
    
    # Naive splitting based on common headers
    # This is quite brittle but standard for a basic MVP
    lines = text.split('\n')
    current_section = None
    
    headers = {
        "experience": "Experience",
        "work history": "Experience",
        "work experience": "Experience",
        "education": "Education",
        "academic background": "Education",
        "skills": "Skills",
        "technical skills": "Skills",
        "projects": "Projects"
    }
    
    for line in lines:
        clean_line = line.strip().lower()
        # Check if line acts as a header
        is_header = False
        for key, val in headers.items():
            if key in clean_line and len(clean_line) < 30: # Limit length to avoid false positives in sentences
                current_section = val
                is_header = True
                break
        
        if not is_header and current_section:
            sections[current_section] += line + "\n"
            
    return sections
