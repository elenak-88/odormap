from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
from IPython.display import Markdown
import requests
import pandas as pd
from langchain_core.messages import HumanMessage, SystemMessage
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from odormap.agent_functions import odor_columns, find_molecules_from_smells, smiles_to_name, find_odors_from_smiles_structure_or_name


load_dotenv()


system_message = ("you are only allowed to answer molecule and/or odor related questions"
                  "Always use your tools and functions to answer"
                  "read the tools before using them"
                  "even if you dont understand what user wrote"
                  "make sure you read the actual names of your tools before using them"
                  "Always use your tools")

# LLM MODEL INITIATION
model = init_chat_model("ministral-3b-latest", model_provider="mistralai")

# AGENT'S TOOLS
tools = [find_molecules_from_smells,
         smiles_to_name,
         find_odors_from_smiles_structure_or_name]

# AGENT INITIATION
odor_map_agent = create_agent(model, tools=tools, system_prompt=system_message)
