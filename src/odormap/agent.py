from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
from IPython.display import Markdown
import requests
import pandas as pd
from langchain_core.messages import HumanMessage, SystemMessage
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from odormap.agent_functions import odor_columns, find_molecules_from_smells, smiles_to_name


load_dotenv()


model = init_chat_model("ministral-3b-latest", model_provider="mistralai")
tools = [find_molecules_from_smells, smiles_to_name]
agent = create_agent(model, tools=tools)


system_message = ("you are only allowed to answer molecule and/or odor related questions"
                  "Always use your tools and functions to answer"
                  "read the tools before using them"
                  "even if you dont understand what user wrote"
                  "make sure you read the actual names of your tools before using them"
                  "Always use your tools")
