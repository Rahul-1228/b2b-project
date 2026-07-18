import pandas as pd
from pprint import pprint

from agents.graph import run_graph

# Load dataset
df = pd.read_csv("sales_data/Lead Scoring.csv")

# Initial state
state = {
    "uploaded_dataframe": df,
    "user_question": "Show me the top 10 hot leads",
    "conversation_history": [],
    "selected_agent": "",
    "intermediate_result": {},
    "final_response": "",
    "charts": None,
    "lead_id": None,
    "filters": {},
    "report_type": None,
}

# Run LangGraph
result = run_graph(state)

print("\n========== COMPLETE RESULT ==========\n")
pprint(result)

print("\n========== AGENT RESPONSE ==========\n")

if "final_response" in result and result["final_response"]:
    print(result["final_response"])
elif "intermediate_result" in result:
    pprint(result["intermediate_result"])
else:
    print("No response returned.")