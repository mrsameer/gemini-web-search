import os
from google import genai
from google.genai import types

# Initialize the client
# Ensure GOOGLE_APPLICATION_CREDENTIALS is set or use api_key if available
# For this environment, we'll assume standard auth or API key availability.
import json

# Initialize the client
# Check for gemini-api-key.json
creds_file = "gemini-api-key.json"
api_key = os.environ.get("GEMINI_API_KEY")
project_id = os.environ.get("GOOGLE_CLOUD_PROJECT")
location = "asia-south1"

if os.path.exists(creds_file):
    try:
        with open(creds_file, 'r') as f:
            creds_data = json.load(f)
            # Check if it's a service account file (has "type": "service_account")
            if "type" in creds_data and creds_data["type"] == "service_account":
                os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = os.path.abspath(creds_file)
                print(f"Loaded Service Account credentials from {creds_file}")
                client = genai.Client(vertexai=True, project=project_id, location=location)
            elif "api_key" in creds_data:
                api_key = creds_data["api_key"]
                print(f"Loaded API Key from {creds_file}")
                client = genai.Client(api_key=api_key, http_options={'api_version': 'v1alpha'})
            else:
                print(f"Unknown format in {creds_file}, attempting to use as ADC if applicable.")
                os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = os.path.abspath(creds_file)
                client = genai.Client(vertexai=True, project=project_id, location=location)
    except Exception as e:
        print(f"Error loading credentials from {creds_file}: {e}")
        # Fallback
        if api_key:
            client = genai.Client(api_key=api_key, http_options={'api_version': 'v1alpha'})
        else:
            client = genai.Client(vertexai=True, project=project_id, location=location)
elif api_key:
    client = genai.Client(api_key=api_key, http_options={'api_version': 'v1alpha'})
else:
    # Fallback to Vertex AI initialization (ADC)
    client = genai.Client(vertexai=True, project=project_id, location=location)

def get_grounded_response(query: str) -> dict:
    """
    Generates a response from Gemini grounded with Google Search.
    """
    try:
        # Note: CodeExecution and GoogleSearch cannot be used together in the same request currently.
        # We will prioritize Google Search for this web search application.
        tools = [
            types.Tool(google_search=types.GoogleSearch())
        ]
        
        response = client.models.generate_content(
            model='gemini-2.5-flash', # User confirmed availability
            contents=query,
            config=types.GenerateContentConfig(
                tools=tools,
                response_modalities=["TEXT"],
            )
        )
        
        # Extract text and grounding metadata
        text = response.text
        grounding_metadata = None
        
        # Check for grounding metadata in candidates
        if response.candidates and response.candidates[0].grounding_metadata:
            grounding_metadata = response.candidates[0].grounding_metadata
        
        # Format citations if available
        citations = []
        if grounding_metadata and grounding_metadata.grounding_chunks:
            for chunk in grounding_metadata.grounding_chunks:
                if chunk.web:
                    citations.append({
                        "title": chunk.web.title,
                        "uri": chunk.web.uri
                    })

        # If code execution happened, we might want to note that, but usually the text result is enough.
        # The text usually contains the code and the output.

        return {
            "answer": text,
            "sources": citations,
            "grounding_metadata": str(grounding_metadata) if grounding_metadata else None
        }
    except Exception as e:
        print(f"Error generating grounded response: {e}")
        return {"answer": "Sorry, I couldn't generate a response at this time.", "error": str(e)}

def summarize_content(content: str, query: str) -> str:
    """
    Summarizes the provided content in the context of the query.
    """
    try:
        prompt = f"""
        You are a helpful research assistant. 
        User Query: "{query}"
        
        Please provide a comprehensive summary of the following content, focusing on answering the user's query.
        If the content is not relevant to the query, summarize the main points of the content.
        
        Content:
        {content[:30000]} # Limit content length to avoid token limits if necessary
        """
        
        response = client.models.generate_content(
            model='gemini-2.0-flash-exp',
            contents=prompt
        )
        return response.text
    except Exception as e:
        print(f"Error summarizing content: {e}")
        return "Error generating summary."
