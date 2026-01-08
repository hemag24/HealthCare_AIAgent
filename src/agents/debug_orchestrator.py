import traceback
import sys
from pathlib import Path

# Add src to path
src_dir = Path(__file__).parent.parent.absolute()
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

try:
    print("Importing Orchestrator...")
    from agents.orchestrator import MultiAgentOrchestrator
    
    print("Initializing...")
    orchestrator = MultiAgentOrchestrator()
    
    query = "What are the side effects of aspirin?"
    print(f"Running query: {query}")
    
    result = orchestrator.run_query(query)
    print("Success!")
    
except Exception:
    print("\nXXX EXCEPTION CAUGHT XXX")
    traceback.print_exc()
