from discord import app_commands
import discord
from ragUtils.ragService import ask_car_reviews_bot_free_text  

def setup(tree: app_commands.CommandTree, guild_id: int):

    @tree.command(
        name="review",
        description="Giving car information based on real user reviews",
        guild=discord.Object(id=guild_id)
    )
    @app_commands.describe(query="Car name or comparison", top_k="Number of results to return")
    async def review(interaction: discord.Interaction, query: str ,top_k: int = 5):
        
        print("COMMAND RECEIVED")
        await interaction.response.defer()
        print("DEFER DONE")

       
        try:
            response = ask_car_reviews_bot_free_text(query, top_k=top_k)
            await interaction.followup.send(response)
        except Exception as e:
            print(f"Error in review command: {e}")
            await interaction.followup.send("Sorry, something went wrong while fetching the reviews.")