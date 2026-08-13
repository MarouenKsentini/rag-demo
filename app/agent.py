# app/agent.py
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from app.ingest import get_vectorstore

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

def create_rag_chain():
    vectorstore = get_vectorstore()
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    llm = ChatOllama(model="llama3.2:1b", temperature=0)

    system_prompt = (
        "You are an AI assistant specialized in model optimization and efficient machine learning.\n"
        "Answer the question strictly based on the following retrieved context. "
        "If you do not know the answer or if it is not in the context, state clearly that you do not know.\n\n"
        "Context:\n{context}"
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])

    rag_chain = (
        {
            "context": retriever | format_docs,
            "input": RunnablePassthrough()
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    class CustomRAGRunner:
        def __init__(self, chain, retriever):
            self.chain = chain
            self.retriever = retriever

        def invoke(self, inputs):
            query = inputs.get("input", "")
            docs = self.retriever.invoke(query)
            answer = self.chain.invoke(query)
            return {
                "answer": answer,
                "context": docs
            }

    return CustomRAGRunner(rag_chain, retriever)