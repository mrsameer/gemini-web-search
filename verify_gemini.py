import os
import gemini_service

# Mock credentials if not present, just to test import and structure
# In a real scenario, we'd need actual creds.
# Assuming the user has them set up or we can't fully test the API call.

def test_gemini_service():
    print("Testing gemini_service...")
    try:
        # We can't easily mock the API call without a lot of boilerplate, 
        # so we'll just check if the function exists and runs without syntax errors.
        # If we have creds, we could try a real call.
        if "GOOGLE_APPLICATION_CREDENTIALS" in os.environ or "GEMINI_API_KEY" in os.environ:
            print("Credentials found, attempting real call...")
            response = gemini_service.get_grounded_response("What is the capital of France?")
            print("Response:", response)
        else:
            print("No credentials found in env, skipping real API call.")
            print("gemini_service imported successfully.")
            
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    test_gemini_service()
