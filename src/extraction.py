import io
from PyPDF2 import PdfReader

def extract_text_from_pdf(file):
    """
    Extracts text from a simplified PDF file object.
    """
    text = ""
    try:
        reader = PdfReader(file)
        for page in reader.pages:
            text += page.extract_text() + "\n"
    except Exception as e:
        print(f"Error reading PDF: {e}")
        return ""
    return text

def extract_text_from_txt(file):
    """
    Extracts text from a text file object.
    """
    try:
        # Streamlit passes a BytesIO-like object, usually need to decode
        string_data = file.getvalue().decode("utf-8")
        return string_data
    except Exception as e:
        print(f"Error reading TXT: {e}")
        return ""

def extract_text(file, filename):
    if filename.endswith('.pdf'):
        return extract_text_from_pdf(file)
    elif filename.endswith('.txt'):
        return extract_text_from_txt(file)
    else:
        return ""
