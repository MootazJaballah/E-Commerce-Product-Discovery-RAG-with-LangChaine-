from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains.retrieval import create_retrieval_chain
from langchain_community.document_loaders import JSONLoader
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma

if __name__ == "__main__":

    print('Loading file....')
    loader = JSONLoader(
        file_path="products_mock_data.json",
        jq_schema=".[].product_name"
    )

    products = loader.load()

    print("Text chunking....")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    splits = text_splitter.split_documents(products)

    print("Preparing model and vectorized database...")
    # Initialize the Ollama embedding model (make sure you ran: ollama pull mxbai-embed-large)
    embeddings = OllamaEmbeddings(
        model="mxbai-embed-large"
    )

    # Create your vector store using Ollama
    vector_store = Chroma.from_documents(
        documents=splits,
        embedding=embeddings,
        persist_directory="./chroma_db"
    )

    retriever = vector_store.as_retriever(search_kwargs={"k":5})
    llm = ChatOllama(
        model="llama3.1",
        temperature=0,
    )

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

    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, question_answer_chain)

    query = "What plant-based products do you have available?"
    print(f"Question is : {query}")

    response = rag_chain.invoke({"input": query})

    print("\nResponse : ")
    print(response["answer"])


