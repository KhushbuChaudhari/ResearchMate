import fitz
import os
from dotenv import load_dotenv
import google.generativeai as genai

# Load API key
load_dotenv()
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

# Load model
model = genai.GenerativeModel("gemini-2.5-flash")

# Read PDF
pdf_path = "papers/sample_paper.pdf"

doc = fitz.open(pdf_path)

text = ""

for page in doc:
    text += page.get_text()

# Keep only first part for now
paper_content = text[:10000]

prompt = f"""
Analyze the following research paper and provide:

1. Title
2. Problem Statement
3. Methodology
4. Key Findings
5. Limitations
6. Future Scope

Paper:
{paper_content}
"""

response = model.generate_content(prompt)

print(response.text)