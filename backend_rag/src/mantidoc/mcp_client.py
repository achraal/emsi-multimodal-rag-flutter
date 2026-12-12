"""Client MCP Maintenance pour la consultation d'historique et la création de tickets."""
from __future__ import annotations

import os
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from src.mantidoc.guardrails import sanitize_untrusted_text

MCP_SERVER_SCRIPT = os.getenv(
    "MCP_MAINTENANCE_SCRIPT",
    "../mcp_maintenance/server.py",
)


class MaintenanceMCPClient:
    """Wrapper sécurisé autour des outils exposés par mcp_maintenance."""

    def __init__(self, max_calls: int = 3) -> None:
        self.max_calls = max_calls
        self.call_count = 0

    def _check_budget(self) -> None:
        if self.call_count >= self.max_calls:
            raise RuntimeError(f"Budget MCP dépassé ({self.max_calls} appels maximum par demande).")
        self.call_count += 1

    async def _call_tool(self, tool_name: str, arguments: dict[str, Any]) -> str:
        self._check_budget()
        server_params = StdioServerParameters(command="python", args=[MCP_SERVER_SCRIPT])
        async with stdio_client(server_params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.call_tool(tool_name, arguments=arguments)
                raw_text = "\n".join(
                    block.text for block in result.content if hasattr(block, "text")
                )
                return sanitize_untrusted_text(raw_text)

    async def get_equipment_history(self, equipment_id: str, user_groups: list[str]) -> str:
        return await self._call_tool(
            "get_equipment_history",
            {"equipment_id": equipment_id, "user_groups": user_groups},
        )

    async def get_open_tickets(self, equipment_id: str, user_groups: list[str]) -> str:
        return await self._call_tool(
            "get_open_tickets",
            {"equipment_id": equipment_id, "user_groups": user_groups},
        )

    async def create_ticket(
        self,
        equipment_id: str,
        title: str,
        description: str,
        approval_token: str,
        idempotency_key: str,
        user_id: str,
    ) -> str:
        return await self._call_tool(
            "create_ticket",
            {
                "equipment_id": equipment_id,
                "title": title,
                "description": description,
                "approval_token": approval_token,
                "idempotency_key": idempotency_key,
                "user_id": user_id,
            },
        )
