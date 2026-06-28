# 🏋️‍♂️ AI Sports & Health Sales Assistant (RAG Chatbot)

An interactive, intelligent chatbot built to act as a professional sales assistant for a sports and health store. This project leverages **Retrieval-Augmented Generation (RAG)** to provide accurate, context-aware product recommendations based on a custom product catalog.

## 🌟 Overview

This project was created to demonstrate a practical implementation of RAG. It transitions a standard backend LangChain script into a fully interactive web interface using **Streamlit**. The chatbot analyzes customer needs, recommends suitable products, cites customer reviews to build trust, and strictly avoids hallucinating unavailable products.

## 🛠️ Tech Stack

* **Frontend:** [Streamlit](https://streamlit.io/) (for the chat interface)
* **LLM Orchestration:** [LangChain](https://www.langchain.com/) (`langchain_classic`, `langchain_community`)
* **LLM & Embeddings:** [Ollama](https://ollama.com/) (Local models: `llama3.1` and `mxbai-embed-large`)
* **Vector Database:** [ChromaDB](https://docs.trychroma.com/)

## 🧠 How It Works (Step-by-Step)

1.  **Data Loading:** The system ingests a custom product catalog (`products_mock_data.json`) using LangChain's `JSONLoader`.
2.  **Text Chunking:** The loaded data is split into smaller, manageable chunks using the `RecursiveCharacterTextSplitter` (chunk size: 1000, overlap: 200). This ensures the context window of the LLM is utilized efficiently without losing important product details.
3.  **Vectorization & Storage:** The text chunks are converted into mathematical vectors using Ollama's `mxbai-embed-large` embedding model and saved locally in a **Chroma Vector Database** (`./chroma_db`).
4.  **Retrieval:** When a user asks a question via the chat interface, the system queries the Chroma database to retrieve the top 5 most relevant product chunks based on semantic similarity.
5.  **Generation:** The retrieved context, along with a strict system prompt (defining the persona as a sales expert), is passed to the **Llama 3.1** model via a retrieval chain. The LLM generates a tailored response based *only* on the provided data.
6.  **Interactive UI:** The entire workflow is cached (to prevent reloading the database on every message) and wrapped in a Streamlit interface, maintaining chat history for a seamless conversational experience.

## 🚀 How to Run Locally

### Prerequisites
1. Install [Ollama](https://ollama.com/) on your machine.
2. Pull the required models by running the following commands in your terminal: