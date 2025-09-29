"""
agents/tools.py

This module implements a suite of educational tools wrapped as LangChain Tool objects,
including data loaders, curriculum explanations, motivational support, story-based teaching,
empathy responses, and detailed Wikipedia lookups. Each function reads prompt templates
from the `prompts/` directory or performs HTTP requests for dynamic content.
"""
import os
import json
import hashlib
import pandas as pd
import requests
from langchain.prompts import PromptTemplate
from langchain_community.chat_models import ChatOpenAI

# Load the OpenAI API key from environment variables
API_KEY = os.getenv("OPENAI_API_KEY")


def load_student_data(query: str) -> str:
    """
    Read the student progress CSV and return a statistical summary.

    Args:
        query (str): Placeholder parameter for compatibility with Tool API.

    Returns:
        str: Textual summary of student performance metrics.
    """
    # Load CSV data from disk
    df = pd.read_csv("data/student_progress.csv")
    # Use pandas describe() to produce count, mean, std, min, max, quartiles
    summary = df.describe().to_string()
    return summary


def academic_prompt_tool(question: str) -> str:
    """
    Generate a curriculum-based academic explanation for a given question.

    Reads the academic prompt template from `prompts/academic_prompt.txt`, fills it,
    and invokes the ChatOpenAI model to produce a step-by-step explanation.

    Args:
        question (str): The student's question or topic.

    Returns:
        str: LLM-generated academic explanation.
    """
    # Read and format the prompt template
    template = open("prompts/academic_prompt.txt").read()
    prompt = PromptTemplate.from_template(template).format(question=question)
    # Initialize LLM with configured API key
    llm = ChatOpenAI(temperature=0.5, openai_api_key=API_KEY)
    # Invoke LLM and return content
    result = llm.invoke(prompt)
    return result.content


def motivational_prompt_tool(topic: str) -> str:
    """
    Generate an encouraging motivational message for the user.

    Reads the motivational prompt template from `prompts/motivational_prompt.txt`, fills it,
    and invokes the ChatOpenAI model to produce affirmations and tips.

    Args:
        topic (str): The user's area of struggle or focus topic.

    Returns:
        str: LLM-generated motivational support text.
    """
    template = open("prompts/motivational_prompt.txt").read()
    prompt = PromptTemplate.from_template(template).format(topic=topic)
    llm = ChatOpenAI(temperature=0.5, openai_api_key=API_KEY)
    result = llm.invoke(prompt)
    return result.content


def story_based_teaching_tool(concept: str) -> str:
    """
    Generate a story or analogy to teach a given concept.

    Reads the story prompt template from `prompts/story_prompt.txt`, fills it,
    and invokes the ChatOpenAI model to produce an illustrative narrative.

    Args:
        concept (str): The physics concept to explain via story.

    Returns:
        str: LLM-generated story-based teaching text.
    """
    template = open("prompts/story_prompt.txt").read()
    prompt = PromptTemplate.from_template(template).format(concept=concept)
    llm = ChatOpenAI(temperature=0.5, openai_api_key=API_KEY)
    result = llm.invoke(prompt)
    return result.content


def empathy_prompt_tool(student_query: str) -> str:
    """
    Generate a supportive, empathetic response to the student's emotional state.

    Reads the empathy prompt template from `prompts/empathy_prompt.txt`, fills it,
    and invokes the ChatOpenAI model to produce a caring message.

    Args:
        student_query (str): The student's input indicating emotional need.

    Returns:
        str: LLM-generated empathetic support text.
    """
    template = open("prompts/empathy_prompt.txt").read()
    prompt = PromptTemplate.from_template(template).format(student_query=student_query)
    llm = ChatOpenAI(temperature=0.5, openai_api_key=API_KEY)
    result = llm.invoke(prompt)
    return result.content


def wiki_detailed_tool(topic: str) -> dict:
    """
    Fetch a concise summary and lead image URL for a given topic from Wikipedia.

    Performs two API calls:
     1) Search for the best matching page title.
     2) Query for the page extract (intro text) and original lead image.

    Args:
        topic (str): The search term or article title.

    Returns:
        dict: {
            'summary': str,  # Plain-text intro extract (or error message)
            'image': str or None  # URL of the lead image, if available
        }
    """
    session = requests.Session()
    # 1) Search endpoint
    search_params = {
        "action": "query",
        "format": "json",
        "list": "search",
        "srsearch": topic,
        "srlimit": 1
    }
    resp = session.get("https://en.wikipedia.org/w/api.php", params=search_params).json()
    results = resp.get("query", {}).get("search", [])
    if not results:
        return {"summary": f"No Wikipedia page found for '{topic}'.", "image": None}
    title = results[0]["title"]

    # 2) Extract + image endpoint
    detail_params = {
        "action": "query",
        "format": "json",
        "prop": "extracts|pageimages",
        "exintro": True,
        "explaintext": True,
        "titles": title,
        "piprop": "original"
    }
    resp2 = session.get("https://en.wikipedia.org/w/api.php", params=detail_params).json()
    pages = resp2.get("query", {}).get("pages", {})
    for _, page in pages.items():
        summary = page.get("extract", "")
        image_url = page.get("original", {}).get("source")
        return {"summary": summary, "image": image_url}

    # Fallback if no page returned
    return {"summary": f"No detailed info for '{topic}'.", "image": None}
