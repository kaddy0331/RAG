import math
import re
from collections import Counter
from dataclasses import dataclass

from langchain_core.documents import Document

import config_data as config


@dataclass
class RankedChunk:
    doc: Document
    score: float


class BM25Index:
    def __init__(self):
        self.docs: list[Document] = []
        self.tokens_list: list[list[str]] = []
        self.doc_lens: list[int] = []
        self.avgdl: float = 0.0
        self.df: Counter[str] = Counter()

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        # keep Chinese chars and English words/numbers
        return re.findall(r"[\u4e00-\u9fff]|[a-zA-Z0-9_]+", (text or "").lower())

    def build(self, docs: list[Document]):
        self.docs = docs
        self.tokens_list = []
        self.doc_lens = []
        self.df = Counter()

        for doc in docs:
            tokens = self._tokenize(doc.page_content)
            self.tokens_list.append(tokens)
            self.doc_lens.append(len(tokens))
            for token in set(tokens):
                self.df[token] += 1

        self.avgdl = (sum(self.doc_lens) / len(self.doc_lens)) if self.doc_lens else 0.0

    def search(self, query: str, top_k: int) -> list[RankedChunk]:
        if not self.docs:
            return []

        q_tokens = self._tokenize(query)
        if not q_tokens:
            return []

        n_docs = len(self.docs)
        k1 = 1.5
        b = 0.75
        scored: list[tuple[int, float]] = []

        for idx, tokens in enumerate(self.tokens_list):
            if not tokens:
                continue
            tf = Counter(tokens)
            dl = self.doc_lens[idx] or 1
            score = 0.0
            for term in q_tokens:
                df = self.df.get(term, 0)
                if df == 0:
                    continue
                idf = math.log(1 + (n_docs - df + 0.5) / (df + 0.5))
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                score += idf * ((freq * (k1 + 1)) / (freq + k1 * (1 - b + b * dl / (self.avgdl or 1))))
            if score > 0:
                scored.append((idx, score))

        scored.sort(key=lambda item: item[1], reverse=True)
        return [RankedChunk(self.docs[i], s) for i, s in scored[:top_k]]


class HybridRetriever:
    def __init__(self, vector_service, embedding, llm):
        self.vector_service = vector_service
        self.embedding = embedding
        self.llm = llm
        self.bm25 = BM25Index()
        self._cache_fingerprint = ""

    def _refresh_bm25_index(self):
        docs = self.vector_service.get_all_documents()
        fingerprint = "|".join(
            f"{doc.metadata.get('source', '')}:{doc.metadata.get('chunk_id', '')}:{hash(doc.page_content)}"
            for doc in docs
        )
        if fingerprint == self._cache_fingerprint:
            return
        self.bm25.build(docs)
        self._cache_fingerprint = fingerprint

    def _hyde_query(self, query: str) -> str:
        if not config.enable_hyde:
            return ""

        prompt = (
            "请把用户问题扩写为一段可能出现在课程资料里的说明文本，"
            "帮助检索召回更多相关内容。只输出扩写后的文本，不要解释。\n"
            f"用户问题：{query}"
        )
        try:
            content = self.llm.invoke(prompt).content
            return (content or "")[: config.hyde_max_chars]
        except Exception:
            return ""

    @staticmethod
    def _doc_key(doc: Document) -> str:
        source = doc.metadata.get("source", "")
        chunk_id = doc.metadata.get("chunk_id", "")
        return f"{source}::{chunk_id}::{hash(doc.page_content)}"

    @staticmethod
    def _cosine(a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(y * y for y in b))
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)

    def _dense_search(self, query: str, top_k: int) -> list[RankedChunk]:
        pairs = self.vector_service.similarity_search_with_score(query, k=top_k)
        # Chroma returns smaller distance for better match
        return [RankedChunk(doc, 1.0 / (1.0 + max(score, 0.0))) for doc, score in pairs]

    def _rrf_fusion(
        self,
        dense_query: list[RankedChunk],
        dense_hyde: list[RankedChunk],
        bm25_query: list[RankedChunk],
        bm25_hyde: list[RankedChunk],
    ) -> list[RankedChunk]:
        weights = {
            "dense_query": 1.0,
            "dense_hyde": 0.8,
            "bm25_query": 1.0,
            "bm25_hyde": 0.6,
        }

        fused: dict[str, tuple[Document, float]] = {}

        def apply(results: list[RankedChunk], weight: float):
            for rank, item in enumerate(results, start=1):
                key = self._doc_key(item.doc)
                bonus = weight / (config.rrf_k + rank)
                if key in fused:
                    doc, score = fused[key]
                    fused[key] = (doc, score + bonus)
                else:
                    fused[key] = (item.doc, bonus)

        apply(dense_query, weights["dense_query"])
        apply(dense_hyde, weights["dense_hyde"])
        apply(bm25_query, weights["bm25_query"])
        apply(bm25_hyde, weights["bm25_hyde"])

        ranked = [RankedChunk(doc, score) for doc, score in fused.values()]
        ranked.sort(key=lambda x: x.score, reverse=True)
        return ranked[: config.hybrid_top_k]

    def _rerank(self, query: str, chunks: list[RankedChunk]) -> list[Document]:
        if not chunks:
            return []

        docs = [item.doc for item in chunks]
        query_vec = self.embedding.embed_query(query)
        doc_vecs = self.embedding.embed_documents([doc.page_content for doc in docs])

        reranked: list[tuple[Document, float]] = []
        max_fusion = max(item.score for item in chunks) or 1.0
        for item, vec in zip(chunks, doc_vecs):
            cosine = self._cosine(query_vec, vec)
            fusion_norm = item.score / max_fusion
            final_score = 0.65 * fusion_norm + 0.35 * cosine
            doc = item.doc
            doc.metadata["final_score"] = round(final_score, 6)
            reranked.append((doc, final_score))

        reranked.sort(key=lambda x: x[1], reverse=True)
        return [doc for doc, _ in reranked[: config.rerank_top_k]]

    def retrieve(self, query: str) -> list[Document]:
        self._refresh_bm25_index()

        hyde_query = self._hyde_query(query)
        dense_query = self._dense_search(query, config.dense_top_k)
        bm25_query = self.bm25.search(query, config.bm25_top_k)

        dense_hyde: list[RankedChunk] = []
        bm25_hyde: list[RankedChunk] = []
        if hyde_query:
            dense_hyde = self._dense_search(hyde_query, config.dense_top_k)
            bm25_hyde = self.bm25.search(hyde_query, config.bm25_top_k)

        fused = self._rrf_fusion(dense_query, dense_hyde, bm25_query, bm25_hyde)
        return self._rerank(query, fused)
