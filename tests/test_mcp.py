import asyncio

from conftest import needs_data


@needs_data
def test_mcp_server_exposes_tools(index_built):
    from hpf.agent.graph import mcp_tools_session

    async def run():
        async with await mcp_tools_session() as tools:
            names = sorted(t.name for t in tools)
            res = await next(t for t in tools if t.name == "list_plans").ainvoke({})
            return names, res
    names, res = asyncio.run(run())
    assert names == sorted(["search_procedure_codes", "list_hospitals", "list_plans", "get_hospital_prices",
                            "search_plan_documents", "estimate_out_of_pocket"])
    assert "trs_ac_hd" in str(res)
