import os
from langchain_community.document_loaders import PythonLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

DB_PATH = "./chroma_db"
DATASET_DIR = "./datasets"

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# Files Collection
documents = []
for root, dirs, files in os.walk(DATASET_DIR):
    for file in files:
        if file.endswith(".py"):
            file_path = os.path.join(root, file)        
            parts = file_path.split(os.sep)
            print(parts)
            library = parts[1]
            topic = parts[2]
            loader = PythonLoader(file_path)
            loaded_docs = loader.load()
            for doc in loaded_docs:
                doc.metadata = {"library": library, "topic": topic, "source": file}
                documents.append(doc)

text_splitter = RecursiveCharacterTextSplitter.from_language(
    language="python", 
    chunk_size=1000, 
    chunk_overlap=100
)
chunks = text_splitter.split_documents(documents)

print(f"Ingesting {len(chunks)} code chunks into {DB_PATH}")
vector_db = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory=DB_PATH
)
print("Complete")
