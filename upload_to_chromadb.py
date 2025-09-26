import os
import chromadb
from dotenv import load_dotenv
from langchain.text_splitter import RecursiveCharacterTextSplitter
from docx import Document  # new import for DOCX handling

# === 1. Load environment variables ===
load_dotenv()  # Looks for .env in current/parent dirs

CHROMA_API_KEY = os.getenv("CHROMA_CLOUD_API_KEY")
CHROMA_TENANT = os.getenv("CHROMA_CLOUD_TENANT")
CHROMA_DB = "IOTSIH"
CHROMA_COLLECTION = "IOTSIHDocx"

if not CHROMA_API_KEY or not CHROMA_TENANT:
    raise EnvironmentError("❌ Missing ChromaDB API key or Tenant ID.")

# === 2. Connect to ChromaDB Cloud ===
client = chromadb.CloudClient(
    api_key=CHROMA_API_KEY,
    tenant=CHROMA_TENANT,
    database=CHROMA_DB
)

# === 3. Load and extract text from DOCX ===
def load_docx_text(path):
    try:
        doc = Document(path)
        paragraphs = [para.text.strip() for para in doc.paragraphs if para.text.strip()]
        text = "\n".join(paragraphs)
        return text
    except Exception as e:
        print(f"❌ Error reading DOCX file: {e}")
        return ""

# === 4. Extract and inspect text ===
docx_path = "./SIHIOT.docx"  # Update with your actual DOCX file path
docx_text = load_docx_text(docx_path)

print(f"📝 Extracted {len(docx_text)} characters from DOCX.")

if not docx_text.strip():
    raise ValueError("❌ No text extracted from DOCX! Check file integrity.")

# === 5. Chunk text ===
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)
chunks = splitter.create_documents([docx_text])

documents = [doc.page_content for doc in chunks]
metadatas = [{"source": "IOT_docx"} for _ in documents]
ids = [f"IOT_docx_{i}" for i in range(len(documents))]

print(f"🧩 Number of chunks: {len(documents)}")
if documents:
    print(f"🔍 First chunk sample:\n{documents[0][:400]}\n---\n")

# === 6. Upload to ChromaDB in batches ===
collection = client.get_or_create_collection(name=CHROMA_COLLECTION)
batch_size = 100

total_uploaded = 0
for i in range(0, len(documents), batch_size):
    try:
        collection.add(
            documents=documents[i:i + batch_size],
            metadatas=metadatas[i:i + batch_size],
            ids=ids[i:i + batch_size]
        )
        print(f"✅ Uploaded batch {i // batch_size + 1} ({i + 1}-{min(i + batch_size, len(documents))})")
        total_uploaded += len(documents[i:i + batch_size])
    except Exception as e:
        print(f"❌ Error in batch {i // batch_size + 1}: {e}")

print(f"🎯 Total uploaded: {total_uploaded} chunks to ChromaDB Cloud in collection '{CHROMA_COLLECTION}'.")
