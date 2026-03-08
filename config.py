import os

from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec, Index

from llama_index.embeddings.openai import OpenAIEmbedding


# Load environment variables from a local .env file if present.
load_dotenv()


PINECONE_INDEX_NAME: str = os.environ.get("PINECONE_INDEX_NAME", "paul-allen-index")
PINECONE_ENVIRONMENT: str = os.environ.get("PINECONE_ENVIRONMENT", "us-east-1")
PINECONE_DIMENSION: int = 1024


def _get_required_env(name: str) -> str:
    """Return a required environment variable or raise a helpful error."""
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(
            f"Environment variable {name} is not set. "
            f"Create a .env file (see .env.example) and set {name}."
        )
    return value


def get_openai_api_key() -> str:
    return _get_required_env("OPENAI_API_KEY")


def get_pinecone_api_key() -> str:
    return _get_required_env("PINECONE_API_KEY")


def get_pinecone_index() -> Index:
    """
    Initialize (and lazily create, if needed) the Pinecone index used
    across the ingestion pipeline and the agent.
    """
    api_key = get_pinecone_api_key()
    pc = Pinecone(api_key=api_key)

    existing_indexes = {idx["name"] for idx in pc.list_indexes()}
    if PINECONE_INDEX_NAME not in existing_indexes:
        pc.create_index(
            name=PINECONE_INDEX_NAME,
            dimension=PINECONE_DIMENSION,
            metric="cosine",
            spec=ServerlessSpec(
                cloud="aws",
                region=PINECONE_ENVIRONMENT,
            ),
        )

    return pc.Index(PINECONE_INDEX_NAME)


def get_embed_model() -> OpenAIEmbedding:
    """
    Return an OpenAIEmbedding configured to produce vectors compatible
    with the Pinecone index dimension.
    """
    # Ensure the OpenAI API key is set before constructing the embedding model.
    get_openai_api_key()
    return OpenAIEmbedding(
        model="text-embedding-3-small",
        dimensions=PINECONE_DIMENSION,
    )

