import json
from typing import Annotated, List, TypedDict
from langchain_core.messages import BaseMessage, AIMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from config import model, index  
from ragUtils.extractVehicles import extract_vehicles_from_query
from ragUtils.ragService import build_context
from ragUtils.groqPrompt import generate_response
from ragUtils.groqCall import call_groq_with_retry


class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]
    query: str
    vehicles: List[str]
    context: str
    is_comparison: bool
    loop_count: int
    feedback: str
    feedback_status: str


def retrieve_node(state: AgentState):
    user_query = state["query"]
    vehicles = extract_vehicles_from_query(user_query)
    is_comparison = len(vehicles) > 1
    
    query_vector = model.encode(["query: " + user_query], normalize_embeddings=True)[0].tolist()
    results = index.query(vector=query_vector, top_k=5, include_metadata=True)
    filtered_matches = [m for m in results.matches if m.score >= 0.65]
    
    if not filtered_matches:
        return {"context": "NO_CONTEXT", "vehicles": vehicles, "is_comparison": is_comparison, "loop_count": 0}
        
    context = build_context(filtered_matches)
    return {"context": context, "vehicles": vehicles, "is_comparison": is_comparison, "loop_count": 0}


def generate_node(state: AgentState):
    user_query = state["query"]
    context = state["context"]
    is_comparison = state["is_comparison"]
    loop_count = state["loop_count"]
    feedback = state.get("feedback", "")
    
    if context == "NO_CONTEXT":
        return {"messages": [AIMessage(content="I don't know.")]}
        
    if loop_count > 0 and feedback:
        adjusted_query = (
            f"{user_query}\n\n"
            f"⚠️ ATTENTION: PREVIOUS ATTEMPT REJECTED BY QUALITY CONTROL\n"
            f"Your previous response failed validation for the following reason: {feedback}\n"
            f"Please rewrite your entire response, making sure to STRICTLY correct this issue."
        )
        response_text = generate_response(adjusted_query, context, is_comparison)
    else:
        response_text = generate_response(user_query, context, is_comparison)
        
    return {"messages": [AIMessage(content=response_text)], "loop_count": loop_count + 1}


def reflect_node(state: AgentState):
    context = state["context"]
    last_response = state["messages"][-1].content
    
    if last_response == "I don't know.":
        return {"feedback_status": "PASS", "feedback": ""}

    eval_messages = [
        {
            "role": "system",
            "content": (
                "You are a strict Quality Control Expert.\n"
                "Audit the generated answer based ONLY on the provided REVIEWS.\n"
                "Check these rules:\n"
                "1. Does the answer include short user quotes (e.g., \"...\")? (Mandatory)\n"
                "2. Did the answer invent any problems NOT mentioned in the REVIEWS?\n"
                "3. CRITICAL: If the requested vehicle is missing from the REVIEWS, the answer must clearly state that no reviews were found for that specific model, rather than filling the answer with other models.\n\n"
                
                "Format output ONLY as a JSON object: {\"passed\": true/false, \"feedback\": \"reason\"}\n"
                "Return ONLY JSON."
            )
        },
        {
            "role": "user",
            "content": f"REVIEWS:\n{context}\n\nGENERATED ANSWER:\n{last_response}"
        }
    ]
    
    eval_output = call_groq_with_retry(
        messages=eval_messages, model="llama-3.3-70b-versatile", temperature=0, max_tokens=200
    )
    
    try:
        result = json.loads(eval_output)

        return {
            "feedback": result.get("feedback", ""),
            "feedback_status": "FAIL" if not result.get("passed", True) else "PASS"
        }
    except:
        return {"feedback": "", "feedback_status": "PASS"}


def should_continue(state: AgentState):
    if state["loop_count"] >= 3:
        print("⚠️ [LangGraph] Loop limit reached (3). Delivering best effort response.")
        return "end"
        return "end"
    if state.get("feedback_status") == "FAIL":
        print(f"❌ [LangGraph] Quality control failed: {state['feedback']}. Launching correction...")
        return "correct"
    print(f"✅ [LangGraph] Quality control passed! ==> feedback: {state.get('feedback', 'None')}")
    return "end"



# ========
# Graph 
# ========
workflow = StateGraph(AgentState)


workflow.add_node("retrieve", retrieve_node)
workflow.add_node("generate", generate_node)
workflow.add_node("reflect", reflect_node)


workflow.add_edge(START, "retrieve")
workflow.add_edge("retrieve", "generate")
workflow.add_edge("generate", "reflect")
workflow.add_conditional_edges(
    "reflect",
    should_continue,
    {
        "correct": "generate", 
        "end": END             
    }
)


car_agent = workflow.compile()