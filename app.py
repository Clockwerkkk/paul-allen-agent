from typing import Optional

import chainlit as cl

from agent import create_paul_allen_agent
from router import PaulAllenRouter

QUERY_NORMALIZATION_PREFIX = (
    "In the context of Paul Allen's biography and activities: "
)


def normalize_query_for_retrieval(user_message: str) -> str:
    """
    Rewrite the user query into the Paul Allen context so retrieval and
    the agent can answer questions that are implicitly about Paul Allen
    (e.g. his projects, ships, events) even when his name is not mentioned.
    """
    if not user_message or not user_message.strip():
        return user_message
    return QUERY_NORMALIZATION_PREFIX + user_message.strip()


@cl.on_chat_start
async def on_chat_start() -> None:
    """
    Initialize the Semantic Router and the LlamaIndex agent when a new
    chat session starts.
    """
    router = PaulAllenRouter()
    agent = create_paul_allen_agent()

    cl.user_session.set("router", router)
    cl.user_session.set("agent", agent)

    await cl.Message(
        content=(
            "Hi! I am a Paul Allen assistant. I can answer questions about "
            "Paul Allen using his Wikipedia page. How can I help you?"
        )
    ).send()


@cl.on_message
async def on_message(message: cl.Message) -> None:
    """
    Main chat workflow:
    - Route the message through the Semantic Router.
    - If blocked, return the predefined response.
    - Otherwise, forward the message to the LlamaIndex agent.
    """
    router: Optional[PaulAllenRouter] = cl.user_session.get("router")
    agent = cl.user_session.get("agent")

    if router is None or agent is None:
        await cl.Message(
            content="The assistant is not initialized correctly. Please refresh the app."
        ).send()
        return

    routing_result = router.route(message.content)
    if routing_result.blocked:
        await cl.Message(content=routing_result.response or "").send()
        return

    normalized_query = normalize_query_for_retrieval(message.content)
    response = await agent.run(normalized_query)
    await cl.Message(content=str(response)).send()

