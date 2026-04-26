md5_path = "./md5.text"

# Chroma
collection_name = "rag_course_docs"
persist_directory = "./chroma_db"

# Text split
chunk_size = 800
chunk_overlap = 120
separators = ["\n\n", "\n", "。", "！", "？", ".", "!", "?", "；", ";", " ", ""]
max_split_char_number = 1000

# Retrieve
dense_top_k = 8
bm25_top_k = 8
hybrid_top_k = 12
rerank_top_k = 6
rrf_k = 60

# HyDE
enable_hyde = True
hyde_max_chars = 700

# Models
embedding_model_name = "text-embedding-v4"
chat_model_name = "qwen3-max-2026-01-23"

# Session
default_session_id = "user_001"
session_config = {"session_id": default_session_id}
