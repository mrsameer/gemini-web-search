from google.genai import types
try:
    print(types.ToolCodeExecution)
    print("ToolCodeExecution found")
except AttributeError:
    print("ToolCodeExecution NOT found")
