import os
from dotenv import load_dotenv
from langchain_unstructured import UnstructuredLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore


load_dotenv()

if __name__ == '__main__':
    loader= UnstructuredLoader(
        file_path = "reactresearchdoc.txt",
        chunking_strategy = "basic",
        max_characters=1000000
    )

    document = loader.load()
    print("spliting...")

    text_splitter = CharacterTextSplitter(
        chunk_size=1000,#limit the chunk size to 1000 characters; 1000 because the OpenAIEmbeddings default is 1536, so we want to leave some room for the embedding to fit in the chunk    
        chunk_overlap=0, #all chunks are independent of each other, so we don't need to overlap them    
    )
    text = text_splitter.split_documents(document)
    print(f"created {len(text)} chunks") #this will print the number of chunks created

    # Strip large metadata fields to stay under Pinecone's 40KB metadata limit
    for doc in text:
        doc.metadata = {
            k: v for k, v in doc.metadata.items()
            if k in ('source', 'page', 'filename') and isinstance(v, (str, int, float, bool))
        }

    embeddings=OpenAIEmbeddings(openai_api_key=os.environ.get("OPENAI_API_KEY"))

    print("Ingesting...")

    # Upload in batches to avoid Pinecone's 2MB request size limit
    batch_size = 20
    index_name = os.environ.get("INDEX_NAME")

    for i in range(0, len(text), batch_size):
        batch = text[i:i + batch_size]
        print(f"Uploading batch {i // batch_size + 1}/{(len(text) + batch_size - 1) // batch_size}...")
        if i == 0:
            vectorstore = PineconeVectorStore.from_documents(
                batch, embeddings, index_name=index_name
            )
        else:
            vectorstore.add_documents(batch)

    print("finish")
