import chromadb
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

EMBED_MODEL = "gemini-embedding-2"
CHAT_MODEL = "gemini-3.5-Flash-lite"
DIMENSIONS = 768
TOP_K = 3
THRESHOLD = 0.6

retry = types.HttpRetryOptions(attempts =5)
client = genai.Client(http_options = types.HttpOptions(retry_options = retry))
collection = chromadb.PersistentClient("vector_store").get_or_create_collection("documents", configuration = {"hnsw": {"space": "cosine"}})

def embed(text: str) -> list[float]:
    """Embed a text string into a vector."""
    result = client.models.embed_content(
        model=EMBED_MODEL,
        contents=text,
        config=types.EmbedContentConfig(output_dimensionality=DIMENSIONS),
    )
    return result.embeddings[0].values