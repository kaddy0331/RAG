import io
import time

import streamlit as st

from knowledge_base import KnowledgeBaseService


def decode_text_bytes(raw: bytes) -> str:
    for enc in ("utf-8", "gbk", "gb18030"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="ignore")


def parse_uploaded_file(uploaded_file) -> str:
    suffix = uploaded_file.name.lower().split(".")[-1]
    raw = uploaded_file.getvalue()

    if suffix in {"txt", "md"}:
        return decode_text_bytes(raw)

    if suffix == "pdf":
        try:
            from pypdf import PdfReader
        except Exception as exc:
            raise RuntimeError("处理 PDF 需要先安装 pypdf") from exc

        reader = PdfReader(io.BytesIO(raw))
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
        return text

    if suffix == "docx":
        try:
            from docx import Document
        except Exception as exc:
            raise RuntimeError("处理 DOCX 需要先安装 python-docx") from exc

        doc = Document(io.BytesIO(raw))
        return "\n".join(para.text for para in doc.paragraphs)

    raise RuntimeError(f"不支持的文件类型: .{suffix}")


st.title("课程知识库入库")
st.caption("支持 txt / md / pdf / docx，自动切分并写入 Chroma")

if "service" not in st.session_state:
    st.session_state["service"] = KnowledgeBaseService()

course_name = st.text_input("课程名称", value="LangChain 入门")
chapter = st.text_input("章节", value="第1章")
operator = st.text_input("操作人", value="kaddy")

uploader_files = st.file_uploader(
    "上传课程文档",
    type=["txt", "md", "pdf", "docx"],
    accept_multiple_files=True,
)

if uploader_files:
    for file in uploader_files:
        st.write(f"文件：{file.name} ({file.size / 1024:.2f} KB)")

if st.button("开始入库", use_container_width=True, disabled=not uploader_files):
    with st.spinner("正在解析并入库..."):
        time.sleep(0.3)
        for file in uploader_files:
            try:
                text = parse_uploaded_file(file)
                result = st.session_state["service"].upload_by_str(
                    data=text,
                    filename=file.name,
                    course_name=course_name,
                    chapter=chapter,
                    operator=operator,
                )
                st.success(result)
            except Exception as exc:
                st.error(f"[{file.name}] 入库失败: {exc}")
