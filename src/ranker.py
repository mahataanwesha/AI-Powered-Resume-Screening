from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd
import numpy as np

def calculate_similarity(job_desc_text, resume_texts):
    """
    Computes Cosine Similarity between Job Description and Resumes using TF-IDF.
    """
    # Corpus = [JD, Resume1, Resume2, ...]
    documents = [job_desc_text] + resume_texts
    
    tfidf_vectorizer = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf_vectorizer.fit_transform(documents)
    
    # Calculate Cosine Similarity
    # cosine_similarity returns a matrix. We want the similarity of
    # the first document (JD) with all others (Resumes).
    similarity_matrix = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:])
    
    # Flatten result to a 1D array
    return similarity_matrix.flatten()

def score_candidates(resumes_data, job_desc_text):
    """
    Ranking Algorithm.
    resumes_data: List of dicts [{'id': 'name', 'text': 'raw text', 'skills': ['...']}, ...]
    job_desc_text: string
    """
    resume_texts = [r['text'] for r in resumes_data]
    
    # 1. Similarity Score (TF-IDF Cosine Similarity)
    similarity_scores = calculate_similarity(job_desc_text, resume_texts)
    
    # 2. Skill Match Score (Set overlap)
    # We first extract skills from JD (assuming we want to match explicit JD skills)
    # Ideally, we would parse the JD for skills same as resumes.
    from src.preprocessing import extract_skills
    jd_skills = set(extract_skills(job_desc_text))
    
    results = []
    
    for idx, resume in enumerate(resumes_data):
        resume_skills = set(resume.get('skills', []))
        
        # Intersection over Union or Intersection over JD Skills (Recall)
        if len(jd_skills) > 0:
            match_count = len(jd_skills.intersection(resume_skills))
            skill_score = match_count / len(jd_skills) # Percentage of required skills met
        else:
            skill_score = 0.0
            
        # Composite Score with weights
        # Adjust weights as needed (e.g., 0.6 similarity, 0.4 explicit skill match)
        sim_score = similarity_scores[idx]
        final_score = (sim_score * 0.7) + (skill_score * 0.3)
        
        results.append({
            "Candidate ID": resume.get('id', f"Resume_{idx+1}"),
            "Similarity Score": round(sim_score, 4),
            "Skill Match Score": round(skill_score, 4),
            "Final Score": round(final_score, 4),
            "Matched Skills": list(jd_skills.intersection(resume_skills)),
            "Missing Skills": list(jd_skills - resume_skills)
        })
        
    # Convert to DataFrame and Rank
    df = pd.DataFrame(results)
    if not df.empty:
        df = df.sort_values(by="Final Score", ascending=False).reset_index(drop=True)
        df.index += 1 # Rank starting at 1
    
    return df
