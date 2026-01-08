"""
Verification Agent
Verifies the generated answer against the retrieved context to ensure accuracy.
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

class VerificationAgent:
    def __init__(self):
        print("Initializing Verification Agent...")
        
        self.api_key = os.getenv("DIAL_API_KEY")
        self.endpoint = "https://ai-proxy.lab.epam.com"
        self.api_version = "2024-02-01"
        self.deployment = "gpt-4"
        
        self.llm = AzureChatOpenAI(
            api_key=self.api_key,
            azure_endpoint=self.endpoint,
            api_version=self.api_version,
            deployment_name=self.deployment,
            temperature=0.0
        )

    def run(self, state: AgentState) -> AgentState:
        """
        Verify the answer.
        """
        answer = state.get("answer", "")
        docs = state.get("retrieved_docs", [])
        context_str = "\n".join(docs)
        
        print(f"✅ Verifying answer...")
        
        prompt = f"""You are a fact-checking assistant.
        Verify if the following Answer is supported by the Context.
        
        Context:
        {context_str}
        
        Answer:
        {answer}
        
        Provide a Confidence Score (0.0 to 1.0) and brief verification notes.
        Format: "Score: <score>\nNotes: <notes>"
        """
        
        try:
            response = self.llm.invoke([HumanMessage(content=prompt)])
            content = response.content
            
            # Parse simple response
            score = 0.5
            notes = content
            
            for line in content.split('\n'):
                if line.startswith("Score:"):
                    try:
                        score = float(line.split(":")[1].strip())
                    except:
                        pass
            
            print(f"Confidence Score: {score}")
            
        except Exception as e:
            print(f"Verification Error: {e}")
            score = 0.0
            notes = f"Verification failed: {e}"

        return {
            "confidence": score,
            "verification_notes": notes
        }
