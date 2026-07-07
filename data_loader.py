from openai import OpenAI
from llama_index.readers.file import PDFReader
from llama_index.core.node_parser import SentenceSplitter
from dotenv import load_dotenv
import os

load_dotenv()



EMBEDD_MODEL = "jina-embeddings-v3"
client = OpenAI(
    api_key=os.getenv("JINA_API_KEY"),
    base_url="https://api.jina.ai/v1"
)


splitter = SentenceSplitter(chunk_size=1000, chunk_overlap=200)


def load_chunk_pdf(path:str):
    docs = PDFReader().load_data(path)
    texts = [d.text for d in docs if getattr(d, "text", None)]
    chunks = []
    for i in texts:
        chunks.extend(splitter.split_text(i))
    return chunks

def embed_text(texts:list[str]) -> list[list[float]]:
    response = client.embeddings.create(
        model = EMBEDD_MODEL,
        input=texts
    )
    return [item.embedding for item in response.data]
