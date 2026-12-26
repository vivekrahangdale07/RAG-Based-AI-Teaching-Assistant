import os
from dotenv import load_dotenv
from google import genai

# Load environment variables
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY not found in .env file")

# Create Gemini client
client = genai.Client(api_key=api_key)

# Send test request
response = client.models.generate_content(
    model="models/gemini-3.5-flash-lite",
    contents="Explain Machine Learning in 2 sentences."
)


print("GEMINI CONNECTION SUCCESSFUL")
print(response.text)