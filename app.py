import os
from openai import OpenAI, models
import  chromadb
from dotenv import  load_dotenv
from  chromadb.utils import embedding_functions
from sentence_transformers import SentenceTransformer

load_dotenv()
openai_key=os.getenv("OPENAI_API_KEY")

print(openai_key)
model = SentenceTransformer("intfloat/e5-base-v2")


sentence_transformer_ef = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="intfloat/e5-base-v2"
)
chroma_client = chromadb.PersistentClient(path="chroma_persistent_storage")
collection_name = "collection_qa"
collection = chroma_client.get_or_create_collection(
    name=collection_name,
    embedding_function=sentence_transformer_ef
)
openai_client=OpenAI(api_key=openai_key,
                     base_url="https://openrouter.ai/api/v1"
)

#resp=openai_client.chat.completions.create(
#    model="deepseek/deepseek-r1-0528:free",
 #   messages=[ {
  #               "role": "user",
   #              "content": "you are an amazing ai "
    #}]
#)
#print(resp)
def load_documents(path):
    documents=[]
    for filename in os.listdir(path):
        if filename.endswith(".txt"):
            with open(
                    os.path.join(path, filename), "r", encoding="utf-8"
            ) as file:
                documents.append({"id": filename, "text": file.read()})
    return documents

def split_text (text, chunk_size=1000, chunk_overlap=20):
    chunks=[]
    start=0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - chunk_overlap
    return chunks

directory_path = "./news_articles"
documents = load_documents(directory_path)

chunked_documents = []
##for doc in documents:
  #  chunks = split_text(doc["text"])
   # for i, chunk in enumerate(chunks):
    #    chunked_documents.append({"id": f"{doc['id']}_chunk{i+1}", "text": "passage: "+ chunk})



def get_embedding(text):
    embedding = model.encode(text)
    print("==== Generating embeddings... ====")
    return embedding


#for doc in chunked_documents:
 #   print("==== Generating embeddings... ====")
  #  doc["embedding"] = get_embedding(doc["text"])



#for doc in chunked_documents:
 #   print("==== Inserting chunks into db;;; ====")
  #  collection.upsert(
   #     ids=[doc["id"]], documents=[doc["text"]], embeddings=[doc["embedding"]]
    #)


def query_documents(question, n_results=2):
    results = collection.query(query_texts=["query: " + question], n_results=n_results)
    ##collection.query(query_texts=question, n_results=n_results)

    relevant_chunks = [doc for sublist in results["documents"] for doc in sublist]
    print("==== Returning relevant chunks ====")
    return relevant_chunks

def generate_response(question, relevant_chunks):
    context = "\n\n".join(relevant_chunks)
    prompt = (
        "You are an assistant for question-answering tasks. Use the following pieces of "
        "retrieved context to answer the question. If you don't know the answer, say that you "
        "don't know. Use three sentences maximum and keep the answer concise."
        "\n\nContext:\n" + context + "\n\nQuestion:\n" + question
    )

    response = openai_client.chat.completions.create(
        model="deepseek/deepseek-r1-0528:free",
        messages=[
            {
                "role": "system",
                "content": prompt,
            },
            {
                "role": "user",
                "content": question,
            },
        ],
    )

    answer = response.choices[0].message
    return answer



question = "tell me about AI replacing TV writers strike"
##relevant_chunks = query_documents(question)
##answer = generate_response(question, relevant_chunks)

## print(answer)

