"""Счётчик фактических обращений к Responses API в рамках поручения."""

from typing import Any

from openai import AsyncOpenAI
from openai.types.responses import Response


class ModelCalls:
    def __init__(self) -> None:
        self.count = 0

    async def create(self, client: AsyncOpenAI, **arguments: Any) -> Response:
        self.count += 1
        return await client.responses.create(**arguments)
