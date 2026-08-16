import os
from dotenv import load_dotenv
from google import genai
load_dotenv()
client = genai.Client() # Uses GEMINI_API_KEY from environment
response = client.models.generate_content(
    model='gemini-3.5-flash',
    contents='How many total service records are present in a 12,000 dataset? Just say 12000'
)
print(response.text)
