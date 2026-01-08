import os
import sys
from pathlib import Path
from dotenv import load_dotenv

# Force load .env
env_path = Path(__file__).parent.parent.parent / ".env"
print(f"Loading .env from: {env_path}")
load_dotenv(dotenv_path=env_path)

api_key = os.getenv("DIAL_API_KEY")
print(f"API Key present: {bool(api_key)}")
if api_key:
    print(f"API Key length: {len(api_key)}")
    print(f"API Key start: {api_key[:4]}...")
    print(f"API Key end: ...{api_key[-4:]}")

# Check imports
sys.path.append(str(Path(__file__).parent.parent))
from utils.dial_client import DIALClient

print("\n--- Testing Chat Completion (GPT-4) ---")
client = DIALClient(model="gpt-4")
try:
    response = client.get_completion([{"role": "user", "content": "Hello"}])
    print(f"Chat Response: {response}")
except Exception as e:
    print(f"Chat Error: {e}")

print("\n--- Testing Embeddings (text-embedding-ada-002) ---")
try:
    # Manual embedding call to bypass text_embedder wrapper for clarity
    emb_response = client.client.embeddings.create(
        model="text-embedding-ada-002",
        input=["test"]
    )
    print("Embedding success!")
    print(f"Vector dim: {len(emb_response.data[0].embedding)}")
except Exception as e:
    print(f"Embedding Error: {e}")
