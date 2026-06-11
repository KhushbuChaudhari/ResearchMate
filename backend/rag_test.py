from langchain_text_splitters import RecursiveCharacterTextSplitter
import fitz

pdf_path = "papers/sample_paper.pdf"

doc = fitz.open(pdf_path)

text = ""

for page in doc:
    text += page.get_text()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = splitter.split_text(text)

print("Number of chunks:", len(chunks))

print("\nFirst chunk:\n")
print(chunks[0])