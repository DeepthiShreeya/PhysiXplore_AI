# -----------------
# High-level LangChain agent orchestrator for PhysiXplore AI
# This file configures the LLM, memory, and available tools, then
# initializes a ReAct-style agent to handle user queries in the chat.

from langchain_community.chat_models import ChatOpenAI
from langchain.memory import ConversationBufferMemory
from langchain.agents import initialize_agent, Tool
from langchain.agents.agent_types import AgentType

# Import custom tool functions for various assistant capabilities
from agents.tools import (
    load_student_data,          # Tool: fetches and summarizes a student's progress data
    academic_prompt_tool,       # Tool: provides step-by-step curriculum-based academic help
    motivational_prompt_tool,   # Tool: generates motivational messages and study tips
    story_based_teaching_tool,  # Tool: explains concepts via narratives and analogies
    empathy_prompt_tool,        # Tool: offers empathetic, supportive responses
    longform_academic_tool,      # Tool: crafts longer academic essays or diagram instructions
)

# Import a tool that fetches NCERT textbook passages via RAG
from rag_retriever import query_ncert_rag

# Import Wikipedia summary tool
from agents.tools import wikipedia_tool  # Tool: retrieves concise summaries from Wikipedia


# ─── LLM & MEMORY SETUP ─────────────────────────────────────────────────────────
# Configure the underlying chat model and in-memory buffer for chat history
llm = ChatOpenAI(temperature=0.5)
memory = ConversationBufferMemory(memory_key="chat_history")

# ─── TOOL REGISTRATION ──────────────────────────────────────────────────────────
# Define each tool with a name, function, and short description. These tools
# become available actions that the agent can invoke when reasoning about a user query.
tools = [
    Tool(
        name="Student Progress Tool",
        func=load_student_data,
        description="Summarize the student's historical performance and scores"
    ),
    Tool(
        name="Academic Assistant",
        func=academic_prompt_tool,
        description="Provide step-by-step help based on academic syllabus"
    ),
    Tool(
        name="Motivational Support",
        func=motivational_prompt_tool,
        description="Generate encouragement, study tips, and affirmations"
    ),
    Tool(
        name="Story-Based Teaching",
        func=story_based_teaching_tool,
        description="Explain concepts through stories or analogies"
    ),
    Tool(
        name="Empathetic Responder",
        func=empathy_prompt_tool,
        description="Offer a kind and supportive response to student concerns"
    ),
    Tool(
        name="NCERT Search",
        func=query_ncert_rag,
        description="Retrieve relevant passages from NCERT textbooks via RAG"
    ),
    Tool(
        name="Long-form Academic Writer",
        func=longform_academic_tool,
        description="Generate extended academic content, essays, or detailed diagrams"
    ),
]

# Append the Wikipedia summary tool separately for clarity
tools.append(
    Tool(
        name="Wikipedia",
        func=wikipedia_tool,
        description="Fetch a concise summary for a topic from Wikipedia"
    )
)

# ─── AGENT INITIALIZATION ───────────────────────────────────────────────────────
# Create a ReAct-style agent that uses the defined tools, the LLM, and the chat memory.
# AgentType.ZERO_SHOT_REACT_DESCRIPTION configures the agent to interpret descriptions
# and choose appropriate tools in a zero-shot manner.
agent = initialize_agent(
    tools=tools,
    llm=llm,
    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    memory=memory,
    verbose=True,  # Enable step-by-step logging for debugging and transparency
)

# The `agent` object can now be called with user input, and it will select tools,
# call them, and compose an answer leveraging both the LLM and tool outputs.
