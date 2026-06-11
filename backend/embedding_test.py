import os
import fitz

from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings

# Load API key
load_dotenv()

# Read PDF
pdf_path = "papers/sample_paper.pdf"

doc = fitz.open(pdf_path)

text = ""

for page in doc:
    text += page.get_text()

# Split into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = splitter.split_text(text)

print("Chunks created:", len(chunks))

# Create embedding model
embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001"
)

# Convert first chunk into embedding
vector = embeddings.embed_query(chunks[0])

print("\nEmbedding length:", len(vector))
print("\nFirst 10 values:")
print(vector[:10])