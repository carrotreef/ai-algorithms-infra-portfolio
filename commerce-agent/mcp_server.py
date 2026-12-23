"""Actual read-only MCP stdio server exposing synthetic catalog tools."""
from mcp.server.fastmcp import FastMCP
from agent import call_tool
from typing import Any
from pydantic import BaseModel
class ToolResult(BaseModel):
    ok: bool
    data: list[dict[str,Any]] | None = None
    error: str | None = None
mcp=FastMCP("synthetic-commerce")
@mcp.tool(structured_output=True)
def search_products(category:str,query:str,max_price_cents:int)->ToolResult:
    """Find in-stock synthetic items within the requested category and budget (integer cents)."""
    return ToolResult(**call_tool("search_products",dict(category=category,query=query,max_price_cents=max_price_cents)))
@mcp.tool(structured_output=True)
def compare_products(ids:list[str])->ToolResult:
    """Return synthetic items sorted by price ascending."""
    return ToolResult(**call_tool("compare_products",dict(ids=ids)))
@mcp.tool(structured_output=True)
def retrieve_policies(product_ids:list[str],query:str)->ToolResult:
    """Retrieve linked synthetic passages with source citation IDs."""
    return ToolResult(**call_tool("retrieve_policies",dict(product_ids=product_ids,query=query)))
if __name__=="__main__": mcp.run(transport="stdio")
