from typing import Optional

from langchain_chroma import Chroma
from langchain_core.documents import Document

import config_data as config


class VectorStoreService:
    def __init__(self, embedding):
        self.embedding = embedding
        self.vector_store = Chroma(
            collection_name=config.collection_name,
            embedding_function=self.embedding,
            persist_directory=config.persist_directory,
        )

    def add_texts(self, texts: list[str], metadatas: list[dict]):
        self.vector_store.add_texts(texts=texts, metadatas=metadatas)

    def get_retriever(self, k: Optional[int] = None):
        top_k = k or config.dense_top_k
        return self.vector_store.as_retriever(search_kwargs={"k": top_k})

    def similarity_search_with_score(self, query: str, k: Optional[int] = None):
        top_k = k or config.dense_top_k
        return self.vector_store.similarity_search_with_score(query, k=top_k)

    def get_all_documents(self) -> list[Document]:
        payload = self.vector_store.get(include=["documents", "metadatas"])
        docs = payload.get("documents") or []
        metadatas = payload.get("metadatas") or []

        results: list[Document] = []
        for idx, text in enumerate(docs):
            metadata = metadatas[idx] if idx < len(metadatas) else {}
            results.append(Document(page_content=text, metadata=metadata or {}))
        return results
