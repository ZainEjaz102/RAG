from pathlib import Path


from langchain_community.document_loaders import PyMuPDFLoader


from langchain_text_splitters import RecursiveCharacterTextSplitter

pdf_path = Path(__file__).parent / "RAG Project Test Notes.pdf"

loader = PyMuPDFLoader(str(pdf_path))
documents = loader.load()
print(documents[0]) 


text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
docs = text_splitter.split_documents(documents)
print(docs[0].page_content)
print(docs[1].page_content)
print(f"---Printing full Document ({len(docs)} pages total)---\n")
for i, doc in enumerate(docs):
    print(f"---printing page {i+1}---\n")
    print(doc.page_content) 

# subprocess.run(["docker", "compose", "up", "-d", "--build"], check=True)
