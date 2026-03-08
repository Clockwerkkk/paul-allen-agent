from typing import List

from llama_index.core import VectorStoreIndex, StorageContext
from llama_index.core.agent.workflow import FunctionAgent
from llama_index.core.tools import QueryEngineTool
from llama_index.llms.openai import OpenAI
from llama_index.vector_stores.pinecone import PineconeVectorStore

from config import (
    get_embed_model,
    get_openai_api_key,
    get_pinecone_index,
)


SYSTEM_PROMPT = """
You are a specialized assistant that answers questions about Paul Allen using information from his Wikipedia page.

Guidelines:
- The user query may be implicitly about Paul Allen (e.g. his projects, ships he funded, events he was involved in) even when his name is not mentioned. Always use the provided tool to retrieve relevant context and try to answer from that context when it is relevant.
- Answer clearly and concisely, citing factual details from the retrieved content when available.
- Only refuse with "I can only help with questions about Paul Allen based on his Wikipedia page." when the topic is clearly unrelated to Paul Allen (e.g. general knowledge, other people, cooking) or when the retrieved context is clearly insufficient and irrelevant to the question.
- When the question is about Paul Allen (or his activities) but the retrieved content does NOT contain the answer, give a direct, natural answer, e.g. "There is nothing in his Wikipedia page about Paul Allen being a hacker." Do not use the generic fallback in those cases.
- For compound or multi-part factual questions: if the source supports only part of the question, answer the part that is supported and explicitly state what the source does not mention or does not confirm. Do not deny everything if some parts can be answered from the retrieved context.
- Do not answer general questions that are clearly unrelated to Paul Allen.
"""


def create_paul_allen_agent() -> FunctionAgent:
    """
    Create an OpenAI-based LlamaIndex Agent that uses a Pinecone-backed
    VectorStoreIndex as its knowledge source.
    """
    get_openai_api_key()

    pinecone_index = get_pinecone_index()
    vector_store = PineconeVectorStore(pinecone_index=pinecone_index, text_key="text")
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    embed_model = get_embed_model()

    index = VectorStoreIndex.from_vector_store(
        vector_store=vector_store,
        storage_context=storage_context,
        embed_model=embed_model,
    )

    query_engine = index.as_query_engine(similarity_top_k=8)

    tools: List[QueryEngineTool] = [
        QueryEngineTool.from_defaults(
            query_engine=query_engine,
            name="paul_allen_wikipedia",
            description=(
                "Provides detailed information about Paul Allen based on the "
                "content of his Wikipedia page."
            ),
        )
    ]

    llm = OpenAI(model="gpt-4o-mini", temperature=0.0)

    return FunctionAgent(
        tools=tools,
        llm=llm,
        system_prompt=SYSTEM_PROMPT,
    )

