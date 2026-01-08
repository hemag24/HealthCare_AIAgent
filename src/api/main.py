"""
FastAPI Main Application
Entry point for the Healthcare Research Intelligence Platform API.
"""
import sys
from pathlib import Path
from fastapi import FastAPI
from contextlib import asynccontextmanager

# Add src to path
src_dir = Path(__file__).parent.parent.absolute()
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from api import routes
from agents.orchestrator import MultiAgentOrchestrator

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifecycle manager to initialize resources on startup.
    """
    print("Startup: Initializing Multi-Agent Orchestrator...")
    try:
        # Initialize the global orchestrator instance in routes
        routes.orchestrator = MultiAgentOrchestrator()
        print("Startup: Orchestrator ready.")
    except Exception as e:
        print(f"Startup Error: {e}")
    
    yield
    
    print("Shutdown: Cleaning up resources...")

app = FastAPI(
    title="Healthcare RAG Platform",
    description="AI-Powered Medical Literature Analysis & Clinical Decision Support",
    version="1.0.0",
    lifespan=lifespan
)

# Include routes
app.include_router(routes.router, prefix="/api/v1")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
