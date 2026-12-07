from operator import itemgetter
import os

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough                                            
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_core.documents import Document

load_dotenv()

print("Initializing Components...")

embeddings = OpenAIEmbeddings()
llm = ChatOpenAI(model="gpt-6.1-sol")

vectorstore = PineconeVectorStore(
    index_name=os.environ["INDEX_NAME"], embedding=embeddings
)


retriever = vectorstore.as_retriever(search_kwargs={"k":4})
#load the vector store and create a retriever that will retrieve the top 4 most relevant documents from the vector store based on the query

prompt = ChatPromptTemplate.from_template("""
Answer the question based only on the following context:
{context}

Question: {question}
""")

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


def create_retrieval_chain_with_lcel():
    retrieval_chain = ( 
        RunnablePassthrough.assign(
            context=itemgetter("question") | retriever | format_docs
        )
        | prompt
        | llm
        | StrOutputParser()
    )
    return retrieval_chain

def main():
    print("Hello from localvectorstore!")

    
    #1. Verify retrieval & run RAG chain
    docs = vectorstore.similarity_search("test query", k=2)
    print(f"Found {len(docs)} documents")

    #2. Run RAG chain with LCEL
    query="What is react in detail?"
    rag_chain = create_retrieval_chain_with_lcel()
    response = rag_chain.invoke({"question": query})
    print("\nAnswer:")
    print(f"Response: {response}")


if __name__ == "__main__":
    main()
