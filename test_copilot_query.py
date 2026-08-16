import os
from dotenv import load_dotenv
import pandas as pd
from src.ai_analysis import process_copilot_query

load_dotenv()

# We can create a dummy df that simulates 12000 records
df = pd.DataFrame({'product_category': ['MacBook Pro'] * 12000, 'failure_mode': ['Battery'] * 12000})

api_key = os.getenv("GEMINI_API_KEY")
print("API Key loaded:", bool(api_key))

response = process_copilot_query("How many total service records are present?", [], df, api_key)
print("Copilot Response:")
print(response)
