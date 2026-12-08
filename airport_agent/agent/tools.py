"""MCP client side: connects to the airport MCP server (airport_agent.mcp_server) over stdio and exposes
its tools as LangChain tools.

The server subprocess loads the data once, so we keep ONE session open for the process lifetime. The session
lives on a dedicated background event loop, which keeps it valid across Streamlit reruns and lets sync code
(Streamlit, terminal) drive the async graph via `run_sync`.
"""
import asyncio
import sys
import threading
from contextlib import AsyncExitStack

from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools

SERVER_NAME = "airports"
SERVER_CONFIG = {
    SERVER_NAME: {
        "command": sys.executable,
        "args": ["-m", "airport_agent.mcp_server"],
        "transport": "stdio",
    }
}

_loop: asyncio.AbstractEventLoop | None = None
_lock = threading.Lock()
_stack: AsyncExitStack | None = None


def _background_loop() -> asyncio.AbstractEventLoop:
    global _loop
    with _lock:
        if _loop is None:
            _loop = asyncio.new_event_loop()
            threading.Thread(target=_loop.run_forever, daemon=True, name="mcp-loop").start()
        return _loop


def run_sync(coroutine):
    """Run a coroutine on the shared background loop and wait for its result."""
    return asyncio.run_coroutine_threadsafe(coroutine, _background_loop()).result()


async def load_tools() -> list:
    """Start the MCP server (once) and return its tools as LangChain tools bound to the persistent session.
    Must run on the background loop: call it through `run_sync`."""
    global _stack
    if _stack is None:
        _stack = AsyncExitStack()
        client = MultiServerMCPClient(SERVER_CONFIG)
        session = await _stack.enter_async_context(client.session(SERVER_NAME))
        return await load_mcp_tools(session)
    raise RuntimeError("MCP tools already loaded; reuse the agent instead of building a second one.")
