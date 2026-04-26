from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableLambda, RunnablePassthrough, RunnableWithMessageHistory
from langchain_community.chat_models.tongyi import ChatTongyi
from langchain_community.embeddings import DashScopeEmbeddings

import config_data as config
from file_history_store import get_history
from hybrid_retriever import HybridRetriever
from vector_stores import VectorStoreService


class RagService:
    def __init__(self):
        self.embedding = DashScopeEmbeddings(model=config.embedding_model_name)
        self.chat_model = ChatTongyi(model=config.chat_model_name)

        self.vector_service = VectorStoreService(embedding=self.embedding)
        self.hybrid_retriever = HybridRetriever(
            vector_service=self.vector_service,
            embedding=self.embedding,
            llm=self.chat_model,
        )

        self.prompt_template = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "你是课程问答助手。请严格基于参考资料回答。\n"
                    "规则：\n"
                    "1) 优先引用资料中的事实，不要编造。\n"
                    "2) 如果参考资料不足，请直接说明缺少信息并给出可补充项。\n"
                    "3) 回答简洁、结构清晰，必要时使用分点。\n"
                    "4) 如果出现来源标记，请保留来源文件名。\n"
                    "\n参考资料：\n{context}",
                ),
                MessagesPlaceholder("history"),
                ("human", "用户问题：{input}"),
            ]
        )

        self.chain = self._build_chain()

    @staticmethod
    def _format_docs(docs: list[Document]) -> str:
        if not docs:
            return "无可用参考资料"

        chunks = []
        for idx, doc in enumerate(docs, start=1):
            source = doc.metadata.get("source", "unknown")
            chapter = doc.metadata.get("chapter", "general")
            score = doc.metadata.get("final_score", "NA")
            chunks.append(
                f"[chunk_{idx}] source={source} chapter={chapter} score={score}\n{doc.page_content}"
            )
        return "\n\n".join(chunks)

    def _prepare_payload(self, value: dict) -> dict:
        # value includes input + history (injected by RunnableWithMessageHistory)
        user_query = value["input"]
        docs = self.hybrid_retriever.retrieve(user_query)
        return {
            "input": user_query,
            "history": value.get("history", []),
            "context": self._format_docs(docs),
        }

    def _build_chain(self):
        base_chain = (
            RunnablePassthrough()
            | RunnableLambda(self._prepare_payload)
            | self.prompt_template
            | self.chat_model
            | StrOutputParser()
        )

        return RunnableWithMessageHistory(
            base_chain,
            get_history,
            input_messages_key="input",
            history_messages_key="history",
        )


if __name__ == "__main__":
    service = RagService()
    question = "课程里怎么定义 RAG 的核心步骤？"
    answer = service.chain.invoke({"input": question}, config.session_config)
    print(answer)
