import streamlit as st
from src.rag import ask_question_debug

st.set_page_config(page_title="Bilingual RAG Assistant", page_icon="🌐")
st.title("Bilingual RAG Assistant (EN ↔ FA)")

q = st.text_input("Ask in English or Persian / سوال خود را بپرسید:")

if q:
    with st.spinner("Retrieving and answering..."):
        res = ask_question_debug(q)

    st.markdown(res["answer"])

    with st.expander(f"Sources ({len(res['sources'])})"):
        for s in res["sources"]:
            st.write(f"- `{s['file']}` — Page {s['page']}")

    with st.expander("Query expansion (debug)"):
        st.json(res["expanded"])
        if res.get("raw"):
            st.code(res["raw"], language="text")