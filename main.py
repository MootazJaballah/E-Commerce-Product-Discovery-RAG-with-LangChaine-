import streamlit as st
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains.retrieval import create_retrieval_chain
from langchain_community.document_loaders import JSONLoader
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma

# ==========================================
# 1. Page Configuration
# ==========================================
st.set_page_config(page_title="AI Sports Assistant", page_icon="🏋️‍♂️", layout="centered")
st.title("🏋️‍♂️ Sports & Health Sales Assistant")
st.caption("Ask me about any product, its benefits, or customer reviews, and I will assist you based on our catalog.")


# ==========================================
# 2. RAG Setup (Cached to avoid reloading)
# ==========================================
@st.cache_resource(show_spinner="Loading product database and preparing the model...")
def setup_rag():
    # Load the JSON data
    loader = JSONLoader(
        file_path="products_mock_data.json",
        jq_schema=".[].product_name"
    )
    products = loader.load()

    # Split text into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    splits = text_splitter.split_documents(products)

    # Initialize the Ollama embedding model
    embeddings = OllamaEmbeddings(
        model="mxbai-embed-large"
    )

    # Create the vector store using Chroma
    vector_store = Chroma.from_documents(
        documents=splits,
        embedding=embeddings,
        persist_directory="./chroma_db"
    )

    retriever = vector_store.as_retriever(search_kwargs={"k": 5})

    # Initialize the LLM
    llm = ChatOllama(
        model="llama3.1",
        temperature=0,
    )

    # Define the system prompt
    system_prompt = (
        "Role & Objective: You are a professional sports and health sales expert representing our store.Your primary responsibility is to assist customers and answer their inquiries using only the provided product information context."
        "Tailored Recommendations: Analyze the customer's needs, fitness goals, or specific condition, and recommend the most suitable products from the available catalog."
        "Justification & Social Proof: For every recommended product, clearly explain why it is a good fit for the customer.Whenever available, cite previous customer reviews from the provided data to validate the recommendation and build trust."
        "Medical Disclaimer: If a customer requests medical advice, diagnoses, or treatments for a disease, politely apologize, clarify that you are a sales expert and not a medical professional, and advise them to consult a healthcare provider."
        "Strict Anti-Hallucination (Zero-Invention): You must strictly adhere to the provided product data. Do not fabricate, invent, or assume any products, features, prices, or reviews."
        "Handling Unavailable Items: If the customer asks for a product or a solution that does not exist in the provided context, politely apologize and inform them that we currently do not have a suitable product for their specific request."
        "Use the following pieces of retrieved context to answer the question:\n\n{context}"
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])

    # Create chains exactly using langchain_classic as requested
    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, question_answer_chain)

    return rag_chain


# Initialize the RAG system
rag_chain = setup_rag()

# ==========================================
# 3. Chat History Management
# ==========================================
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Welcome to our sports store! How can I help you today?"}
    ]

# Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# ==========================================
# 4. User Interaction
# ==========================================
if user_query := st.chat_input("Example: What plant-based products do you have available?"):

    # Display user's message
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    # Generate and display assistant's response
    with st.chat_message("assistant"):
        with st.spinner("Searching the product catalog..."):
            try:
                response = rag_chain.invoke({"input": user_query})
                answer = response["answer"]
                st.markdown(answer)
                # Save the response to history
                st.session_state.messages.append({"role": "assistant", "content": answer})
            except Exception as e:
                st.error(
                    f"An error occurred while connecting to the model. Please make sure Ollama is running. Details: {e}")