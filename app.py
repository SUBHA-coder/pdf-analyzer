import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings


# 🔑 Set up Groq API key
groq_api_key = "xxx"
 # <-- Replace with your actual key

# 🎨 Streamlit UI
st.set_page_config(page_title="PDF Reader and Summarizer", layout="wide")
st.title("📄 PDF Reader and Summarizer 🤖")
st.markdown("Upload one or more PDF files and ask questions about their content.")

# 🔄 Initialize session state
if "vector_db" not in st.session_state:
    st.session_state.vector_db = None
if "docs_processed" not in st.session_state:
    st.session_state.docs_processed = False

# 📂 File Uploader
uploaded_files = st.sidebar.file_uploader(
    "Upload your PDF files here", type="pdf", accept_multiple_files=True
)

# ⚙️ Document Processing
if uploaded_files and not st.session_state.docs_processed:
    with st.spinner("Processing your documents..."):
        documents = []
        for uploaded_file in uploaded_files:
            temp_path = f"temp_{uploaded_file.name}"
            with open(temp_path, "wb") as f:
                f.write(uploaded_file.getbuffer())

            loader = PyPDFLoader(temp_path)
            documents.extend(loader.load())

        # Split text into chunks
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=150,
            separators=["\n\n", "\n", " ", ""]
        )
        docs = text_splitter.split_documents(documents)

        # Embeddings
        embeddings = HuggingFaceEmbeddings(
            model_name="BAAI/bge-small-en-v1.5",
            model_kwargs={"device": "cpu"},  # Change to "cuda" if GPU available
            encode_kwargs={"normalize_embeddings": True}
        )

        # Create Vector DB
        st.session_state.vector_db = Chroma.from_documents(docs, embeddings)
        st.session_state.docs_processed = True
        st.success("✅ Documents processed successfully! You can now ask questions.")

# 💬 Chat Interface
if st.session_state.docs_processed:
    st.markdown("---")
    st.subheader("💬 Ask a question about the PDF(s)")

    user_query = st.text_input(
        "Enter your query here (e.g., 'Summarize the document', 'What are the key findings?')",
        key="user_query"
    )

    if st.button("Generate Response"):
        if user_query.strip():
            if st.session_state.vector_db:
                with st.spinner("Thinking... 🤔"):
                    # Initialize Groq LLM
                    llm = ChatGroq(model_name="llama-3.1-8b-instant", groq_api_key=groq_api_key)


                    # Prompt Template
                    prompt_template = """
                    You are a helpful assistant. You are given a user query and relevant chunks from PDF documents.
                    Answer the question concisely and accurately based ONLY on the provided context.
                    If the answer is not in the context, say "I cannot find the answer to that question in the provided documents."

                    Context:
                    {context}

                    Question:
                    {question}

                    Answer:
                    """
                    PROMPT = PromptTemplate(
                        template=prompt_template,
                        input_variables=["context", "question"]
                    )

                    # Retrieval-Augmented Generation (RAG) Chain
                    retriever = st.session_state.vector_db.as_retriever()
                    qa_chain = RetrievalQA.from_chain_type(
                        llm=llm,
                        chain_type="stuff",
                        retriever=retriever,
                        return_source_documents=False,
                        chain_type_kwargs={"prompt": PROMPT}
                    )

                    # Run Query
                    response = qa_chain.invoke({"query": user_query})

                    # Display Answer
                    st.write("---")
                    st.markdown("### 📝 Response")
                    st.info(response["result"])
            else:
                st.error("⚠️ Please upload and process a document first.")
        else:
            st.warning("⚠️ Please enter a query to get a response.")
