"""
UI Utilities
Helper functions and API client for the Streamlit application.
"""
import requests
import os

API_URL = os.getenv("API_URL", "http://localhost:8000/api/v1")

def query_api(query: str):
    """
    Send a query to the backend API.
    """
    try:
        response = requests.post(
            f"{API_URL}/query",
            json={"query": query},
            timeout=60
        )
        response.raise_for_status()
        return response.json()
    except requests.exceptions.ConnectionError:
        return {"error": "Could not connect to backend API. Is it running?"}
    except Exception as e:
        return {"error": f"API Error: {str(e)}"}

def format_confidence(score: float) -> str:
    """Format confidence score as a string with emoji."""
    if score >= 0.8:
        return f"🟢 High ({score:.2f})"
    elif score >= 0.5:
        return f"🟡 Medium ({score:.2f})"
    else:
        return f"🔴 Low ({score:.2f})"
