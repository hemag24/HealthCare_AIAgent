"""
Multi-Agent Orchestrator
Coordinates the Retrieve-Reason-Verify workflow using LangGraph.
"""
import sys
from pathlib import Path
from dotenv import load_dotenv

# Add src to path
src_dir = Path(__file__).parent.parent.absolute()
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from langgraph.graph import StateGraph, END
from agents.states import AgentState
from agents.retriever_agent import RetrieverAgent
from agents.reasoning_agent import ReasoningAgent
from agents.verification_agent import VerificationAgent

class MultiAgentOrchestrator:
    def __init__(self):
        print("Initializing Multi-Agent Orchestrator...")
        
        # Initialize Agents
        self.retriever = RetrieverAgent()
        self.reasoning = ReasoningAgent()
        self.verification = VerificationAgent()
        
        # Build Graph
        self.workflow = self._build_graph()
        self.app = self.workflow.compile()
        print("✓ Graph compiled successfully.")

    def _build_graph(self):
        """Construct the LangGraph workflow."""
        workflow = StateGraph(AgentState)
        
        # Add Nodes
        workflow.add_node("retrieve", self.retriever.run)
        workflow.add_node("reason", self.reasoning.run)
        workflow.add_node("verify", self.verification.run)
        
        # Define Edges
        workflow.set_entry_point("retrieve")
        workflow.add_edge("retrieve", "reason")
        workflow.add_edge("reason", "verify")
        workflow.add_edge("verify", END)
        
        return workflow

    def run_query(self, query: str):
        """Run the full pipeline for a query."""
        print(f"\n🚀 Starting pipeline for: '{query}'")
        inputs = {"query": query}
        
        result = self.app.invoke(inputs)
        
        print("\n" + "="*50)
        print("FINAL RESULTS")
        print("="*50)
        print(f"Answer: {result.get('answer')}")
        print(f"Confidence: {result.get('confidence')}")
        print(f"Sources: {result.get('sources')}")
        print("="*50)
        
        return result

def main():
    if len(sys.argv) > 1:
        query = sys.argv[1]
    else:
        query = "What are the common side effects of metformin?"
        
    orchestrator = MultiAgentOrchestrator()
    orchestrator.run_query(query)

if __name__ == "__main__":
    main()
