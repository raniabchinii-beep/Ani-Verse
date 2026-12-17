"""LangChain tool objects (tool calling, lab 08) built from the plain functions of anime_tools.py."""
from langchain_core.tools import tool

from src.anime_tools import ALL_TOOLS as _FUNCTIONS

TOOLS = [tool(fn) for fn in _FUNCTIONS]
TOOL_MAP = {t.name: t for t in TOOLS}
