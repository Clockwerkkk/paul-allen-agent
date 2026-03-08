import logging
from typing import List

import requests  # type: ignore[import]
from bs4 import BeautifulSoup

from llama_index.core import Document, VectorStoreIndex, StorageContext
from llama_index.core.node_parser import SentenceSplitter
from llama_index.vector_stores.pinecone import PineconeVectorStore

from config import (
    get_embed_model,
    get_pinecone_index,
)


WIKIPEDIA_URL = "https://en.wikipedia.org/wiki/Paul_Allen"

WIKIPEDIA_HEADERS = {
    "User-Agent": (
        "PaulAllenSemanticAgent/1.0 "
        "(https://example.com; contact@example.com)"
    )
}


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def fetch_wikipedia_page(url: str) -> str:
    """
    Download the Wikipedia page and return the extracted main text content.
    """
    logger.info("Downloading Wikipedia page: %s", url)
    response = requests.get(url, headers=WIKIPEDIA_HEADERS, timeout=30)
    try:
        response.raise_for_status()
    except requests.HTTPError as e:
        if response.status_code == 403:
            raise RuntimeError(
                "Wikipedia returned 403 Forbidden. This is usually due to "
                "missing or blocked User-Agent headers or network-level blocking. "
                "Try again later or adjust the User-Agent / network settings."
            ) from e
        raise

    soup = BeautifulSoup(response.text, "html.parser")

    content_div = soup.find("div", id="bodyContent")
    if not content_div:
        content_div = soup

    paragraphs = [p.get_text(separator=" ", strip=True) for p in content_div.find_all("p")]
    text = "\n\n".join(p for p in paragraphs if p)

    logger.info("Downloaded and extracted %d characters of text.", len(text))
    return text


def build_documents_from_text(text: str) -> List[Document]:
    """
    Split the raw text into smaller chunks and convert them into LlamaIndex Documents.
    """
    splitter = SentenceSplitter(chunk_size=1024, chunk_overlap=100)
    logger.info("Splitting text into chunks for indexing.")
    nodes = splitter.get_nodes_from_documents([Document(text=text)])
    documents = [Document(text=node.get_content(), metadata={"source": "Paul Allen Wikipedia"}) for node in nodes]
    logger.info("Created %d document chunks.", len(documents))
    return documents


def ingest() -> None:
    """
    End-to-end ingestion pipeline:
    - Download Wikipedia page
    - Split into chunks
    - Generate embeddings with OpenAI via LlamaIndex
    - Store vectors in a Pinecone index
    """
    raw_text = fetch_wikipedia_page(WIKIPEDIA_URL)
    documents = build_documents_from_text(raw_text)

    pinecone_index = get_pinecone_index()
    vector_store = PineconeVectorStore(pinecone_index=pinecone_index, text_key="text")
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    embed_model = get_embed_model()

    logger.info("Building VectorStoreIndex and pushing embeddings to Pinecone.")
    VectorStoreIndex.from_documents(
        documents,
        storage_context=storage_context,
        embed_model=embed_model,
        show_progress=True,
    )

    logger.info("Ingestion completed. Pinecone index has been populated.")


if __name__ == "__main__":
    ingest()

