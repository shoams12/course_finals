"""
Assignment 3 — RAG: Chat with a Word Document  (FREE version — no API key)
Document: jewelry_store_handbook.docx (customer service handbook of a jewelry store)

Install once:
    python -m pip install langchain langchain-community langchain-classic chromadb docx2txt sentence-transformers

Free local LLM (Ollama):
    1. Install Ollama from https://ollama.com
    2. Run once:  ollama pull llama3.2
"""

# ── Windows fix ─────────────────────────────────────────────
# On some Windows computers, Smart App Control blocks a file of the "grpc" package,
# and then chromadb fails to import. chromadb only needs grpc for online telemetry
# (not for our local database), so if grpc is blocked we replace that one piece
# with an empty placeholder. On computers where grpc works, nothing changes.
import sys, types
try:
    import grpc  # noqa: F401
except ImportError:
    sys.modules["grpc"] = None
    _otlp = types.ModuleType("opentelemetry.exporter.otlp.proto.grpc.trace_exporter")

    class OTLPSpanExporter:
        def __init__(self, *args, **kwargs):
            pass

    _otlp.OTLPSpanExporter = OTLPSpanExporter
    sys.modules[_otlp.__name__] = _otlp
# ─────────────────────────────────────────────────────────────

from langchain_community.document_loaders import Docx2txtLoader
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_community.llms import Ollama

# In newer LangChain versions these moved to new packages — this works with both
try:
    from langchain.text_splitter import RecursiveCharacterTextSplitter
except ImportError:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
try:
    from langchain.chains import RetrievalQA
except ImportError:
    from langchain_classic.chains import RetrievalQA


# ── STEP 1: Load the Word document ─────────────────────────
loader = Docx2txtLoader("jewelry_store_handbook.docx")
docs = loader.load()
print(f"Loaded {len(docs)} document(s)")

# ── STEP 2: Split into chunks ───────────────────────────────
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,      # characters per chunk
    chunk_overlap=60,    # overlap to preserve context at boundaries
)
chunks = splitter.split_documents(docs)
print(f"Split into {len(chunks)} chunks")

# ── STEP 3: Embed and store in ChromaDB ────────────────────
import shutil
shutil.rmtree("./chroma_docx_db", ignore_errors=True)  # start fresh, so re-running doesn't duplicate chunks

# Free local embeddings — no API key needed
embeddings = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="./chroma_docx_db"
)
print("Vector store created and persisted.")

# ── STEP 4–5: Retrieve and Answer ──────────────────────────
# Free local LLM — requires Ollama running with llama3.2 pulled
llm = Ollama(model="llama3.2")

qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=vectorstore.as_retriever(search_kwargs={"k": 3}),
    return_source_documents=True
)

# ── Ask your 5 questions ──────────────────────────────────
questions = [
    "Can I wear my jewelry while swimming in the pool or the sea?",
    "I have a nickel allergy. Which materials are safe for me?",
    "How can I find my ring size at home without a ring sizer?",
    "Can I return a personalized name necklace if I don't like it?",
    "How early should a bride order her wedding jewelry, and what help does the store offer?",
    "Who won the 2022 World Cup?"
]

for question in questions:
    result = qa_chain.invoke({"query": question})
    print(f"\n❓ {question}")
    print(f"🤖 {result['result']}")
    print("\n📚 Retrieved context:")
    for i, src in enumerate(result["source_documents"], 1):
        print(f"  [{i}] ...{src.page_content[:200]}...")
