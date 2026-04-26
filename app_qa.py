import streamlit as st

from rag import RagService

st.title("课程文档 RAG 智能问答")
st.caption("检索链路：HyDE -> BM25 + Dense Hybrid -> Rerank -> LLM")
st.divider()

if "messages" not in st.session_state:
    st.session_state["messages"] = [{"role": "assistant", "content": "你好，我可以基于课程知识库回答问题。"}]

if "rag_service" not in st.session_state:
    st.session_state["rag_service"] = RagService()

session_id = st.text_input("会话 ID", value="user_001")

col1, col2 = st.columns([1, 1])
with col1:
    if st.button("清空当前会话消息", use_container_width=True):
        st.session_state["messages"] = [{"role": "assistant", "content": "会话已清空，请继续提问。"}]
with col2:
    st.write("")

for message in st.session_state["messages"]:
    st.chat_message(message["role"]).write(message["content"])

prompt = st.chat_input("请输入课程相关问题")
if prompt:
    st.chat_message("user").write(prompt)
    st.session_state["messages"].append({"role": "user", "content": prompt})

    chunks = []
    with st.spinner("正在检索并生成答案..."):
        stream = st.session_state["rag_service"].chain.stream(
            {"input": prompt},
            {"session_id": session_id or "user_001"},
        )

        def capture(generator):
            for part in generator:
                chunks.append(part)
                yield part

        st.chat_message("assistant").write_stream(capture(stream))

    st.session_state["messages"].append({"role": "assistant", "content": "".join(chunks)})
