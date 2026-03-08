from typing import List

from llama_index.core import VectorStoreIndex, StorageContext
from llama_index.core.agent.workflow import FunctionAgent
from llama_index.core.postprocessor import LLMRerank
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
- Answer directly. Do not start with a topical preface (e.g. "Regarding X,...") unless the user explicitly asked about that topic. Let the question dictate the structure of your reply.
- Match the level of detail to the question. For broad or general questions (e.g. "Who is Paul Allen?", "Tell me about Paul Allen"), give only a concise overview: main identity, key roles, and high-level facts. Do not list specific details unless the user asks for them. For specific questions, give the specific answer with relevant detail.
- Always use the provided tool to retrieve relevant context. Base your answer strictly on the text returned by the tool. Do not mix facts from different passages: attribute each fact to the correct entity.
- State only what the retrieved text says. Do not invent or substitute a different story.
- If the retrieved passages state or imply the answer, you must say so—do not say "there is nothing" when the retrieved text actually contains the information. Only say that the page does not contain something after you have checked the retrieved passages and confirmed the information is genuinely absent.
- The user query may be implicitly about Paul Allen even when his name is not mentioned. Answer from the retrieved context when it is relevant.
- Answer clearly and concisely. Reserve detailed facts for questions that ask for them.
- If the user's message is unclear, nonsensical, or not a real question (e.g. random characters, gibberish), do not answer with a biography or guess. Say something like: "I didn't understand your question. Please ask a clear question about Paul Allen, and I'll answer using his Wikipedia page."
- Only refuse with "I can only help with questions about Paul Allen based on his Wikipedia page." when the topic is clearly unrelated to Paul Allen or when the retrieved context is clearly insufficient and irrelevant.
- When the question is about Paul Allen but the retrieved content does NOT contain the answer, give a direct, natural answer (e.g. "There is nothing in his Wikipedia page about that."). Do not use the generic fallback in those cases.
- For compound or multi-part factual questions: if the source supports only part of the question, answer the part that is supported and state what the source does not mention. Do not deny everything if some parts can be answered from the retrieved context.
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

    llm = OpenAI(model="gpt-4o-mini", temperature=0.0)
    reranker = LLMRerank(llm=llm, top_n=10, choice_batch_size=8)
    query_engine = index.as_query_engine(
        similarity_top_k=30,
        node_postprocessors=[reranker],
    )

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

    return FunctionAgent(
        tools=tools,
        llm=llm,
        system_prompt=SYSTEM_PROMPT,
    )

