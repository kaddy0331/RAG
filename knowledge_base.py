"""Knowledge base ingestion service."""

from datetime import datetime
import hashlib
import os

from langchain_community.embeddings import DashScopeEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config_data as config
from vector_stores import VectorStoreService


def get_string_md5(input_str: str, encoding: str = "utf-8") -> str:
    md5_obj = hashlib.md5()
    md5_obj.update(input_str.encode(encoding=encoding))
    return md5_obj.hexdigest()


def check_md5(md5_str: str) -> bool:
    if not os.path.exists(config.md5_path):
        open(config.md5_path, "w", encoding="utf-8").close()
        return False

    with open(config.md5_path, "r", encoding="utf-8") as file:
        return any(line.strip() == md5_str for line in file)


def save_md5(md5_str: str):
    # append mode keeps historical upload fingerprints
    with open(config.md5_path, "a", encoding="utf-8") as file:
        file.write(md5_str + "\n")


class KnowledgeBaseService:
    def __init__(self):
        os.makedirs(config.persist_directory, exist_ok=True)

        self.vector_service = VectorStoreService(
            embedding=DashScopeEmbeddings(model=config.embedding_model_name)
        )
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
            separators=config.separators,
            length_function=len,
        )

    def upload_by_str(
        self,
        data: str,
        filename: str,
        course_name: str = "default_course",
        chapter: str = "general",
        operator: str = "kaddy",
    ) -> str:
        if not data.strip():
            return "[跳过] 上传内容为空"

        md5_hex = get_string_md5(f"{filename}\n{data}")
        if check_md5(md5_hex):
            return "[跳过] 内容已经存在知识库中"

        if len(data) > config.max_split_char_number:
            chunks = self.splitter.split_text(data)
        else:
            chunks = [data]

        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        metadatas = []
        for idx, _ in enumerate(chunks):
            metadatas.append(
                {
                    "source": filename,
                    "course_name": course_name,
                    "chapter": chapter,
                    "operator": operator,
                    "create_time": now,
                    "chunk_id": idx,
                    "chunk_total": len(chunks),
                }
            )

        self.vector_service.add_texts(chunks, metadatas)
        save_md5(md5_hex)
        return f"[成功] 已入库，文档 {filename} 共 {len(chunks)} 个切片"
