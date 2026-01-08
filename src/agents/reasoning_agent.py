"""
Reasoning Agent
Synthesizes partial information into a coherent medical answer using LLM.
"""
import os
import sys
from pathlib import Path
from dotenv import load_dotenv
from langchain_openai import AzureChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from agents.states import AgentState

# Load .env
env_path = Path(__file__).parent.parent.parent / ".env"
load_dotenv(dotenv_path=env_path)

class ReasoningAgent:
    def __init__(self):
        print("Initializing Reasoning Agent...")
        
        self.api_key = os.getenv("DIAL_API_KEY")
        self.endpoint = "https://ai-proxy.lab.epam.com"
        self.api_version = "2024-02-01"
        self.deployment = "gpt-4" # Or gpt-4
        
        if not self.api_key:
             print("Warning: DIAL_API_KEY not found.")
        
        self.llm = AzureChatOpenAI(
            api_key=self.api_key,
            azure_endpoint=self.endpoint,
            api_version=self.api_version,
            deployment_name=self.deployment,
            temperature=0.0
        )

    def run(self, state: AgentState) -> AgentState:
        """
        Generate answer based on retrieved context.
        """
        query = state["query"]
        docs = state.get("retrieved_docs", [])
        graph = state.get("graph_context", [])
        
        print(f"🧠 Reasoning about: {query}")
        
        context_str = "\n".join(docs)
        if graph:
            context_str += "\nGraph Insights:\n" + "\n".join(graph)
            
        system_prompt = """You are an expert medical research assistant.
        Use the provided context to answer the user's question accurately.
        Cite specific papers or sources if available in the context.
        If the context is insufficient, state what is missing.
        """
        
        user_message = f"""Context:
        {context_str}
        
        Question: {query}
        """
        
        try:
            response = self.llm.invoke([
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_message)
            ])
            answer = response.content
        except Exception as e:
            answer = f"Error generating answer: {e}"
            print(f"LLM Error: {e}")

        return {"answer": answer}
