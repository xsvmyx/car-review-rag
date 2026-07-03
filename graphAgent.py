import json
from typing import Annotated, List, TypedDict
from langchain_core.messages import BaseMessage, AIMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from config import model, index  
from ragUtils.extractVehicles import extract_vehicles_from_query
from ragUtils.groqPrompt import generate_response ,build_context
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
    
    if not vehicles:
        return {
            "context": "NO_VEHICLE", 
            "vehicles": [], 
            "is_comparison": False, 
            "loop_count": 0
        }
        
   
    is_comparison = len(vehicles) > 1
    
    query_vector = model.encode(["query: " + user_query], normalize_embeddings=True)[0].tolist()
    results = index.query(vector=query_vector, top_k=4, include_metadata=True,threshold=0.68)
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
    vehicles = state.get("vehicles", [])  
    
    if last_response == "I don't know.":
        return {"feedback_status": "PASS", "feedback": ""}

    eval_messages = [
     {
            "role": "system",
            "content": (
                "You are a strict Quality Control Expert.\n"
                "Audit the generated answer based ONLY on the provided REVIEWS and the TARGET VEHICLES requested by the user.\n\n"
                "Check these rules strictly:\n"
                "1. Does the answer include short user quotes (e.g., \"...\")? (Mandatory if the target vehicle is discussed)\n"
                "2. Did the answer invent any problems NOT mentioned in the REVIEWS?\n"
    
                "3. CRITICAL: If a TARGET VEHICLE is missing from the REVIEWS, the answer MUST ONLY state that no reviews or information were found for that specific model. It is FORBIDDEN to summarize, describe, list strengths/problems, or provide quotes for ANY other models (like Ford Fiesta, etc.) that happen to be in the context. If the target is missing but the answer still reviews a different model to fill space, you MUST mark 'passed': false."
                #
                "4. IF THE TARGET VEHICLE IS NOT IN THE REVIEWS , MENTION IT ONLY IF THE NAMES ARE CLOSE ENOUGH OR SAME BRAND Ex: Lamborghini Estoque and Range Rover Evoque"
                #"4. IF THE TARGET VEHICLE IS MISSING, the bot must NOT summarize other models. However, it is allowed to add ONE short sentence listing what models from the same brand are available. Example: 'I don't have reviews for the Ford Mondeo ST220. However, I do have reviews for the Ford Fiesta ST.' If the bot goes beyond this and starts giving quotes or listing strengths of the Fiesta, mark 'passed': false."
                "\n\nFormat output ONLY as a JSON object: {\"passed\": true/false, \"feedback\": \"reason\"}\n"

                "Return ONLY JSON."
            )
        },
        {
            "role": "user",
            "content": f"TARGET VEHICLES REQUESTED: {vehicles}\n\nREVIEWS:\n{context}\n\nGENERATED ANSWER:\n{last_response}"
        }
    ]
    
    eval_output = call_groq_with_retry(
        messages=eval_messages, model="llama-3.3-70b-versatile", temperature=0, max_tokens=200
    )
    
    try:
        result = json.loads(eval_output)
        # ⚠️ TRÈS IMPORTANT : Il faut mettre à jour "feedback_status" dans le dictionnaire de retour 
        # pour que should_continue puisse le lire correctement !
        status = "FAIL" if not result.get("passed", True) else "PASS"
        return {
            "feedback": result.get("feedback", ""),
            "feedback_status": status
        }
    except:
        return {"feedback": "Failed to parse evaluation JSON", "feedback_status": "FAIL"}


def fallback_node(state: AgentState):
    user_query = state["query"]
    print("\n*****FALLBACK****")
    
    prompt = [
        {
            "role": "system",
            "content": (
                "You are CarReviewer, an advanced AI assistant specialized ONLY in exploring, summarizing, and comparing car reviews.\n"
                "The user's input does not mention any car model, make, or automotive brand.\n"
                "Politely remind them of your specialized purpose. Briefly explain what you can do "
                "(e.g., analyze owner feedback, asking about pros/cons, compare models) and invite them to specify a vehicle model."
            )
        },
        {"role": "user", "content": user_query}
    ]
    
    response_text = call_groq_with_retry(
        messages=prompt, model="llama-3.3-70b-versatile", temperature=0.7, max_tokens=300
    )
    

    return {"messages": [AIMessage(content=response_text)], "loop_count": 3}






def should_continue(state: AgentState):
    if state["loop_count"] >= 3:
        print("⚠️ [LangGraph] Loop limit reached (3). Delivering best effort response.")
        return "end"
        return "end"
    if state.get("feedback_status") == "FAIL":
        print(f"❌ [LangGraph] Quality control failed ==> feedback: {state['feedback']}. Launching correction...")
        return "correct"
    print(f"✅ [LangGraph] Quality control passed! ==> feedback: {state.get('feedback', 'None')}")
    return "end"


def route_after_retrieve(state: AgentState):
    if state["context"] == "NO_VEHICLE":
        return "fallback"
    return "generate"



# ========
# Graph 
# ========
 

 
workflow = StateGraph(AgentState)

 
workflow.add_node("retrieve", retrieve_node)
workflow.add_node("generate", generate_node)
workflow.add_node("reflect", reflect_node)
workflow.add_node("fallback", fallback_node) 


workflow.set_entry_point("retrieve")


workflow.add_conditional_edges(
    "retrieve",
    route_after_retrieve,
    {
        "fallback": "fallback",
        "generate": "generate"
    }
)


workflow.add_edge("generate", "reflect")


workflow.add_conditional_edges(
    "reflect",
    should_continue,
    {
        "correct": "generate",
        "end": END
    }
)


workflow.add_edge("fallback", END)


car_agent = workflow.compile()