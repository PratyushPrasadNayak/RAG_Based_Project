# ======================================
# Import Libraries
# ======================================

import os
import pytesseract
from pdf2image import convert_from_path

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from transformers import pipeline


# ======================================
# Configuration
# ======================================

# Change this to your actual PDF path
pdf_path = r"C:\Users\LENOVO\OneDrive\Documents\mkdir data\jagannath.pdf"

# Tesseract installation path
pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

# Poppler path
poppler_path = (
    r"C:\Users\LENOVO\Downloads\Release-24.07.0-0\poppler-24.07.0\Library\bin"
)


# ======================================
# Check PDF file
# ======================================

if not os.path.exists(pdf_path):
    print("ERROR: PDF file not found.")
    print("Current path:", pdf_path)
    exit()

print("PDF found successfully!")
print("Starting OCR process...")


# ======================================
# Convert PDF pages to images
# ======================================

try:
    images = convert_from_path(
        pdf_path,
        poppler_path=poppler_path,
        dpi=200
    )

    print("Total pages converted:", len(images))

except Exception as e:
    print("PDF conversion error:")
    print(e)
    exit()


# ======================================
# OCR Extract Text
# ======================================

all_text = ""

for i, image in enumerate(images):
    print(f"Reading page {i+1}/{len(images)}")

    text = pytesseract.image_to_string(
        image,
        lang="eng"
    )

    all_text += text + "\n"


if len(all_text.strip()) == 0:
    print("No text extracted from OCR.")
    exit()


print("\nTotal characters extracted:", len(all_text))


# ======================================
# Split Text
# ======================================

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = splitter.split_text(all_text)

print("Total chunks created:", len(chunks))


# ======================================
# Create Embeddings
# ======================================

print("Loading embedding model...")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# ======================================
# Create FAISS Vector Database
# ======================================

print("Creating vector database...")

vector_db = FAISS.from_texts(
    chunks,
    embeddings
)

print("Vector database ready!")


# ======================================
# Load AI Model
# ======================================

print("Loading AI model...")

llm = pipeline(
    "text-generation",
    model="google/flan-t5-base",
    max_new_tokens=256
)

print("AI model ready!")


# ======================================
# Question Answer System
# ======================================

print("\n========== OCR RAG Chat Started ==========")

while True:

    question = input("\nAsk your question (type 'exit' to quit): ")

    if question.lower() == "exit":
        print("Goodbye!")
        break

    results = vector_db.similarity_search(
        question,
        k=3
    )

    context = ""

    for doc in results:
        context += doc.page_content + "\n"


    prompt = f"""
You are a PDF assistant.

Answer the question only from the given context.

If the answer does not exist in the context, say:
I could not find the answer in the PDF.

Context:
{context}

Question:
{question}

Answer:
"""


    answer = llm(prompt)

    print("\n========================")
    print("Answer from PDF")
    print("========================")
    print(answer[0]["generated_text"])