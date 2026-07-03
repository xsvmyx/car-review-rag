from discord import app_commands
import discord
from graphAgent import car_agent  

def setup(tree: app_commands.CommandTree, guild_id: int):

    @tree.command(
        name="review",
        description="Giving car information based on real user reviews",
        guild=discord.Object(id=guild_id)
    )
    @app_commands.describe(query="Car name or comparison", top_k="Number of results to return (historiquement géré par le graphe)")
    async def review(interaction: discord.Interaction, query: str, top_k: int = 5):
        
        print(f"📦 COMMAND RECEIVED: '{query}'")
        await interaction.response.defer()
        print("⏳ DEFER DONE")

        try:
           
            initial_state = {
                "query": query,
                "messages": [],
                "context": "",
                "is_comparison": False, 
                "loop_count": 0,
                "feedback": "",
                "vehicles": []
            }
     
            final_state = car_agent.invoke(initial_state)
            
       
            bot_response = final_state["messages"][-1].content
            
          
            await interaction.followup.send(bot_response)
            
        except Exception as e:
            print(f"❌ Error in review command: {e}")
            await interaction.followup.send("Sorry, something went wrong while fetching the reviews.")