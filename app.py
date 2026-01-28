import streamlit as st
import pandas as pd
from src.extraction import extract_text
from src.preprocessing import clean_text, extract_skills, extract_sections
from src.ranker import score_candidates

# Set page config for a cleaner look
st.set_page_config(page_title="AI Resume Screen & Ranker", layout="wide")

def main():
    st.title("🤖 AI-Powered Resume Screening & Ranking System")
    st.markdown("""
    Upload a **Job Description** and **Candidate Resumes** to automatically rank them based on:
    - **Content Similarity** (TF-IDF & Cosine Similarity)
    - **Skill Matching** (Keyword overlap)
    """)

    # --- Sidebar for Job Description ---
    st.sidebar.header("1. Job Description (JD)")
    jd_input_option = st.sidebar.radio("Input format:", ("Paste Text", "Upload File (.txt/.pdf)"))
    
    jd_text = ""
    if jd_input_option == "Paste Text":
        jd_text = st.sidebar.text_area("Paste text here...", height=300)
    else:
        jd_file = st.sidebar.file_uploader("Upload JD", type=["pdf", "txt"], key="jd_uploader")
        if jd_file:
            jd_text = extract_text(jd_file, jd_file.name)

    # --- Main Area for Resumes ---
    st.header("2. Upload Resumes")
    uploaded_resumes = st.file_uploader("Upload multiple resumes (PDF or TXT)", type=["pdf", "txt"], accept_multiple_files=True)

    if st.button("Analyze & Rank Candidates"):
        if not jd_text or len(jd_text.strip()) < 10:
            st.error("Please provide a valid Job Description.")
            return
        
        if not uploaded_resumes:
            st.error("Please upload at least one resume.")
            return

        with st.spinner("Processing documents..."):
            # Prepare data list
            resumes_data = []
            
            # Progress bar
            progress_bar = st.progress(0)
            total_files = len(uploaded_resumes)
            
            for i, file in enumerate(uploaded_resumes):
                # 1. Extraction
                raw_text = extract_text(file, file.name)
                
                # 2. Preprocessing & Skill Extraction
                # (We do this per resume)
                skills_found = extract_skills(raw_text)
                sections = extract_sections(raw_text) # Optional: could display these later
                
                resumes_data.append({
                    "id": file.name,
                    "text": clean_text(raw_text), # Use cleaned text for TF-IDF
                    "raw_text": raw_text,         # Keep raw for display
                    "skills": skills_found,
                    "sections": sections
                })
                
                # Update progress
                progress_bar.progress((i + 1) / total_files)

            # 3. Clean JD as well
            cleaned_jd = clean_text(jd_text)
            
            # 4. Ranking
            # We assume the ranking function expects a list of dicts and the *cleaned* JD text 
            # (or handles cleaning internally; let's pass clean just to be safe if our ranker expected raw, 
            # let's verify ranker.py: It vectorizes directly. If we pass cleaned text, it tokenizes cleaned text. 
            # Usually better to pass cleaned text to TF-IDF to avoid noise.)
            
            # Actually, looking at src/ranker.py, it takes documents list. 
            # Ideally both JD and Resumes should be preprocessed similarly.
            # ranker.py's calculate_similarity takes strings.
            ranking_df = score_candidates(resumes_data, cleaned_jd)
            
            st.success("Analysis Complete!")
            
            # --- Display Results ---
            st.subheader("🏆 Candidate Rankings")
            
            # Formatting the dataframe for display
            display_df = ranking_df.copy()
            
            # Highlight max score
            st.dataframe(display_df.style.background_gradient(subset=['Final Score'], cmap='Greens'))
            
            # --- Detailed Breakdown ---
            st.markdown("---")
            st.subheader("🔍 Detailed Analysis")
            
            # Select candidate to view details
            selected_candidate_id = st.selectbox("Select Candidate to View Details:", ranking_df['Candidate ID'])
            
            if selected_candidate_id:
                # Get the detailed dictionary for this candidate
                candidate_metrics = ranking_df[ranking_df['Candidate ID'] == selected_candidate_id].iloc[0]
                candidate_data = next((item for item in resumes_data if item["id"] == selected_candidate_id), None)
                
                c1, c2, c3 = st.columns(3)
                c1.metric("Final Score", f"{candidate_metrics['Final Score']:.2f}")
                c2.metric("Similarity", f"{candidate_metrics['Similarity Score']:.2f}")
                c3.metric("Skill Match", f"{candidate_metrics['Skill Match Score']*100:.0f}%")
                
                st.write("**Matched Skills:**")
                st.info(", ".join(candidate_metrics['Matched Skills']) if candidate_metrics['Matched Skills'] else "None")
                
                st.write("**Missing Skills (from JD):**")
                st.warning(", ".join(candidate_metrics['Missing Skills']) if candidate_metrics['Missing Skills'] else "None")
                
                with st.expander("View Extracted Resume Text"):
                    st.text(candidate_data['raw_text'] if candidate_data else "Error retrieving text")

if __name__ == "__main__":
    main()
