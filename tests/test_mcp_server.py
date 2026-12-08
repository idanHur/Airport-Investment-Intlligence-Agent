import asyncio
import json

from airport_agent import mcp_server

EXPECTED = {"find_airport", "rank_airports", "compare_airports", "long_haul_share", "unmet_demand", "data_coverage"}


def _call(name, arguments):
    content = asyncio.run(mcp_server.mcp.call_tool(name, arguments))
    return json.loads(content[0].text)


def test_server_exposes_the_six_tools_with_descriptions():
    tools = asyncio.run(mcp_server.mcp.list_tools())
    assert {tool.name for tool in tools} == EXPECTED
    assert all(tool.description for tool in tools)


def test_data_coverage_through_the_protocol():
    result = _call("data_coverage", {})
    assert "limitations" in result and "years_available" in result


def test_unknown_airport_returns_error_dict_not_exception(monkeypatch):
    monkeypatch.setattr(mcp_server, "_metrics", lambda: __import__("tests.test_scoring", fromlist=["x"])._metrics())
    result = _call("unmet_demand", {"airport_code": "ZZZ"})
    assert "error" in result
