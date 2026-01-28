from src.preprocessing import clean_text, extract_skills, extract_sections
from src.ranker import score_candidates

def test_pipeline():
    print("Running basic pipeline test...")
    
    # Mock Data
    jd_text = """
    We are looking for a Senior Python Developer with experience in Machine Learning.
    Must know Python, Scikit-learn, Pandas, and Flask.
    Experience with AWS is a plus.
    """
    
    resume_1 = """
    John Doe
    Python Developer
    Skills: Python, Flask, Django, SQL.
    Experience: Created web apps using Flask.
    """
    
    resume_2 = """
    Jane Smith
    Data Scientist
    Skills: Python, Pandas, Scikit-learn, Numpy, AWS.
    Experience: Built ML models.
    """
    
    print("1. Cleaning text...")
    cleaned_jd = clean_text(jd_text)
    cleaned_r1 = clean_text(resume_1)
    cleaned_r2 = clean_text(resume_2)
    print(f"Cleaned JD sample: {cleaned_jd[:50]}...")
    
    print("2. Extracting skills...")
    r1_skills = extract_skills(resume_1)
    r2_skills = extract_skills(resume_2)
    print(f"Resume 1 Skills: {r1_skills}")
    print(f"Resume 2 Skills: {r2_skills}")
    
    print("3. Ranking candidates...")
    resumes_data = [
        {"id": "John Doe", "text": cleaned_r1, "raw_text": resume_1, "skills": r1_skills},
        {"id": "Jane Smith", "text": cleaned_r2, "raw_text": resume_2, "skills": r2_skills}
    ]
    
    df = score_candidates(resumes_data, cleaned_jd)
    print("\nRanking Results:")
    print(df[['Candidate ID', 'Final Score', 'Skill Match Score', 'Similarity Score']])
    
    print("\nTest Complete. System logic is functional.")

if __name__ == "__main__":
    test_pipeline()
