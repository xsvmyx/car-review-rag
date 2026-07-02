from graphAgent import car_agent

print("\n" + "="*50)
print("🚀 CAR REVIEWS BOT READY (WITH LANGGRAPH REFLECT)")
print("="*50 + "\n")

while True:
    print("Entrez 'exit' ou 'quit' pour quitter.")
    user_input = input("👤 You: ").strip()
    if user_input.lower() in ['exit', 'quit']:
        break

    if not user_input:
        continue

    print("🤖 Thinking...", end="\r", flush=True)
    try:
        
        initial_state = {
            "query": user_input,
            "messages": [],
            "loop_count": 0
        }
        
       
        final_state = car_agent.invoke(initial_state)
        
        
        response = final_state["messages"][-1].content
        
        print(" " * 50, end="\r")
        print(f"🤖 CarFinder:\n{response}\n")
        
        
    except Exception as e:
        print(f"\n❌ Erreur : {e}\n")