from ragUtils.groqCall import call_groq_with_retry
import json
from config import LLM



# -------------------------
# Extract vehicles from user query with Groq
# -------------------------
def extract_vehicles_from_query(user_query):
    """
    Groq will extract the year and vehicule name in a smart way
    """
    messages = [
        {
            "role": "system",
            "content": (
                "You are a vehicle extraction expert.\n"
                "Extract ALL vehicles mentioned in the user query with no repetition.\n\n"
                
                "STRICT RULES:\n"
                "1. Extract ONLY what the user explicitly mentions. If they only specify a brand (e.g., 'Suzuki'), do NOT invent, assume, or add a model name to it.\n"
                "2. If no year is provided, extract just the Make + Model (e.g., 'Toyota Camry').\n"
                "3. If only a brand is provided, extract just the brand (e.g., 'Suzuki').\n"
                "4. Ignore technical terms like engine names (V6, Ecoboost), features, or specs. Focus ONLY on extracting the vehicle brand/model.\n\n"
                
                "Return ONLY a JSON array of vehicle strings.\n"
                "Format: year + make + model (e.g., '2007 Toyota 4Runner')\n"
                "If no vehicle or brand is mentioned, return an empty array [].\n\n"
                
                "Examples:\n"
                "- 'is the 2007 Toyota Solara reliable?' → ['2007 Toyota Solara']\n"
                "- 'what can you tell me about Suzuki?' → ['Suzuki']\n"
                "- 'is the NA V6 is the lowest consumption engine from the Lotus Evora?' → ['Lotus Evora']\n"
                "- 'compare 2007 4Runner and 2009 Xterra' → ['2007 Toyota 4Runner', '2009 Nissan Xterra']\n\n"
                "Return ONLY the JSON array, nothing else."
            )
        },
        {
            "role": "user",
            "content": user_query
        }
    ]
    
    response = call_groq_with_retry(
        messages=messages,
        model=LLM,
        temperature=0,
        max_tokens=100
    )
    # print("*********\n")
    # print(response)

    try:
        vehicles = json.loads(response)
        return vehicles if isinstance(vehicles, list) else []
    except:
        return []