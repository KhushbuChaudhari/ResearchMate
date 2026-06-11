import os
import fitz
from dotenv import load_dotenv

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS

import google.generativeai as genai

load_dotenv()

# Gemini setup
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
model = genai.GenerativeModel("gemini-2.5-flash")

# Read PDF
doc = fitz.open("papers/sample_paper.pdf")

text = ""

for page in doc:
    text += page.get_text()

# Chunking
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = splitter.split_text(text)

# Embeddings
embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001"
)

# FAISS
vectorstore = FAISS.from_texts(
    chunks,
    embedding=embeddings
)

# User Question
while True:
    
    question = input("\nAsk a question (or type 'exit'): ")

    if question.lower() == "exit":
        print("Goodbye!")
        break

    docs = vectorstore.similarity_search(
        question,
        k=3
    )

    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )

    prompt = f"""
You are a research paper assistant.

Answer ONLY using the provided context.

If the answer is not present in the context,
respond:
'I could not find enough evidence in the paper.'

Format your response as:

📌 Direct Answer

🧠 Simple Explanation

💡 Real-world Analogy

📖 Evidence from Paper

🎯 Key Takeaway

Context:
{context}

Question:
{question}
"""

    response = model.generate_content(prompt)

    print("\n" + "="*60)
    print(response.text)
    print("="*60)