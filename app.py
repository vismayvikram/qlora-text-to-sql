"""Launch with py -3.14 -m streamlit run app.py --server.address localhost"""
import os
import sqlite3
import pandas as pd
import streamlit as st

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

st.set_page_config(page_title="Club SQL", page_icon=":material/database:", layout="centered")


@st.cache_resource(show_spinner="Loading the QLoRA model on the GPU...")
def load():
    import demo
    return demo.load_model()


def choose(question):
    st.session_state.question = question
    st.session_state.run_example = True


st.caption("Qwen2.5-Coder 1.5B  /  QLoRA  /  SQLite")
st.title("Ask the club database")
st.write("Ask about students, their year of study, or who belongs to Robotics and Drama.")

examples = {
    "Robotics members": "Which students are members of the Robotics club?",
    "Student count": "How many students are there?",
    "List clubs": "What are the names of all clubs?",
}
st.session_state.setdefault("question", next(iter(examples.values())))
with st.form("query", border=False):
    question = st.text_input("Your question", key="question", max_chars=300).strip()
    submit = st.form_submit_button("Generate SQL and run", type="primary", icon=":material/play_arrow:")

with st.container(horizontal=True):
    for label, example in examples.items():
        st.button(label, on_click=choose, args=(example,))

run_example = st.session_state.pop("run_example", False)
if submit or run_example:
    if not question:
        st.warning("Enter a question or choose an example.")
    else:
        try:
            model, tokenizer = load()
            import demo
            with st.spinner("Generating SQL and querying SQLite..."):
                sql, columns, rows = demo.ask(model, tokenizer, question)
            st.subheader("Generated SQL")
            st.code(sql, language="sql", wrap_lines=True)
            st.subheader("Results")
            if rows:
                st.dataframe(pd.DataFrame(rows, columns=columns), hide_index=True, width="stretch")
            else:
                st.info("No matching rows.")
        except sqlite3.Error as error:
            st.warning("The model couldn't produce a working query. Try rephrasing your question.")
            st.code(str(error), language="text", wrap_lines=True)
        except (RuntimeError, OSError) as error:
            st.error("Check the CUDA environment and local weights. If GPU memory is full, close the notebook kernel.")
            st.text(str(error))

with st.expander("Database schema"):
    st.code("""members      (member_id, name, year)
clubs        (club_id, club_name)
memberships  (member_id, club_id)""", language="text")
    st.caption("Fictional college data. Queries run in memory with writes disabled. Up to 100 rows are shown.")
