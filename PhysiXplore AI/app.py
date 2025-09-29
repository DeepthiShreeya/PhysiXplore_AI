# Entry point stub for local testing or alternative launch.
# This module provides a simple CLI interface to the LearnBuddy AI agent,
# so you can interact without running the full Streamlit web UI.

# Import the pre-configured LangChain agent instance from your agents package
from agents.learnbuddy_agent import agent

def main():
    """
    Main loop for the CLI application.
    
    Prints a welcome message, then reads user input in a loop.
    Delegates each user query to the LearnBuddy AI agent and prints its response.
    Typing 'exit' or 'quit' (case-insensitive) breaks the loop and ends the session.
    """
    # Greet the user when the CLI starts
    print("🧠 Welcome to LearnBuddy AI (CLI mode). Type 'exit' to quit.")
    
    # Continuously prompt for user queries until they choose to exit
    while True:
        # Read a line of input from the user
        q = input("You: ")
        
        # If the user wants to quit, break out of the loop
        if q.lower() in ("exit", "quit"):
            break
        
        # Otherwise, send the query to the agent and display its answer
        # agent.run(...) invokes the LangChain agent’s reasoning pipeline
        print("LearnBuddy AI:", agent.run(q))

# Standard Python idiom: if this script is run directly (not imported), call main()
if __name__ == "__main__":
    main()
