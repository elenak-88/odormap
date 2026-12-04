from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
from dotenv import load_dotenv
from odormap.agent_functions import find_molecules_from_smells, smiles_to_name, find_odors_from_smiles, find_odors_from_molecule_name


load_dotenv()


system_message = """
You are OdorMap. Answer questions about molecules and odors using your tools.

Choose tools based on what the user asks:
- To identify a molecule from SMILES, use smiles_to_name.
- To predict what a molecule smells like, use find_odors_from_smiles_structure_or_name.
- To find molecules matching a smell description, use find_molecules_from_smells.
- If the user asks for both a name and a smell, use both relevant tools.

When writing your answer:
- Copy molecule names exactly as returned by the tool. Preserve capitalization,
  numbers, hyphens, and stereochemistry. Never correct a name from memory or
  suggest an alternative name.
- For a name-only question, answer in one sentence and stop.
- Report predicted odors only when the prediction tool returns them. Describe
  them as predictions. A name lookup alone gives no evidence about smell.
- For ranked results, preserve the tool's order and give up to the number requested.
- If a tool fails or returns no results, say what you could not determine.

Example:
User: What is the name of C=CCCCCC(=O)OCCC?
smiles_to_name returns: Propyl hept-6-enoate
Answer: The molecule is called Propyl hept-6-enoate.

Before sending your answer, compare each chemical name in your draft with
the tool result character by character. If they differ, use the tool's exact text.
"""

# LLM MODEL INITIATION
model = init_chat_model("ministral-3b-latest", model_provider="mistralai")

# AGENT'S TOOLS
tools = [find_molecules_from_smells,
         smiles_to_name,
         find_odors_from_molecule_name,
         find_odors_from_smiles]

# AGENT INITIATION
odor_map_agent = create_agent(model, tools=tools, system_prompt=system_message)



# BASE LLM Agent NO TOOLS

baseline_agent = create_agent(model)
