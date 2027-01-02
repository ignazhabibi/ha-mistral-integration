"""Web search tool for conversation agents.

Mistral offers its built-in web search only through the Conversations API,
which cannot run Home Assistant tools. The chat model therefore gets the
search as an ordinary tool next to the Home Assistant tools, and the tool
answers each query with a separate, stateless conversation. This way one turn
can search the web and control devices.
"""

from __future__ import annotations

from typing import Any, cast, override

import probatio
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import llm
from homeassistant.util import dt as dt_util

from . import MistralConfigEntry
from .chat import extract_content_text
from .const import CONF_MODEL, CONF_REASONING_EFFORT, DOMAIN

WEB_SEARCH_API_ID = "mistral_web_search"
WEB_SEARCH_TOOL_NAME = "web_search"

_API_PROMPT = (
    "Use the web_search tool for current or specific facts you cannot know, such as "
    "news, weather forecasts, sports results, opening hours, or prices. Do not use "
    "it for the state or control of this smart home. Name sources only when asked, "
    "and never read out web addresses."
)
_SEARCH_INSTRUCTIONS = (
    "Always use the web search tool before you answer, even if you think you know "
    "the answer. Answer factually and briefly, in the language of the question. "
    "Say so if the search does not answer the question. Today is {date}."
)


class WebSearchTool(llm.Tool):
    """Tool that answers a query with Mistral's built-in web search."""

    name = WEB_SEARCH_TOOL_NAME
    title = "Web search"
    description = "Search the web and return a short answer with its sources."
    parameters = probatio.Schema(
        {
            probatio.Required(
                "query",
                description=(
                    "A complete, self-contained question. Include the place or date "
                    "when they matter, but no other personal details."
                ),
            ): str
        }
    )
    annotations = llm.ToolAnnotations(read_only=True, destructive=False)
    integration = DOMAIN

    def __init__(self, entry: MistralConfigEntry, subentry_id: str) -> None:
        """Initialize the tool for one conversation subentry."""
        self._entry = entry
        self._subentry_id = subentry_id

    @override
    async def async_call(
        self,
        hass: HomeAssistant,
        tool_input: llm.ToolInput,
        llm_context: llm.LLMContext,
    ) -> llm.ToolResult:
        """Answer the query with a stateless Mistral conversation.

        Raises:
            HomeAssistantError: If the search fails or returns no answer. The
                chat log passes the error on to the model.
        """
        args = self.parameters(tool_input.tool_args)
        # A chat log keeps its tools between turns, so the client and options
        # are looked up on each call to survive a reload of the config entry.
        data = self._entry.subentries[self._subentry_id].data
        payload: dict[str, Any] = {
            "model": data[CONF_MODEL],
            "inputs": args["query"],
            "instructions": _SEARCH_INSTRUCTIONS.format(
                date=dt_util.now().date().isoformat()
            ),
            "tools": [{"type": "web_search"}],
            # Do not keep the conversation on Mistral's servers.
            "store": False,
            "stream": False,
        }
        if effort := data.get(CONF_REASONING_EFFORT):
            payload["completion_args"] = {"reasoning_effort": effort}
        response = await self._entry.runtime_data.async_start_conversation(payload)
        return llm.ToolResult(data=_parse_response(response))


class WebSearchAPI(llm.API):
    """LLM API that provides only the web search tool.

    It is not registered in Home Assistant, because it belongs to one agent.
    """

    def __init__(
        self, hass: HomeAssistant, entry: MistralConfigEntry, subentry_id: str
    ) -> None:
        """Initialize the API for one conversation subentry."""
        super().__init__(hass=hass, id=WEB_SEARCH_API_ID, name="Mistral web search")
        self._tool = WebSearchTool(entry, subentry_id)

    @override
    async def async_get_api_instance(
        self, llm_context: llm.LLMContext
    ) -> llm.APIInstance:
        """Return an instance with the web search tool."""
        return llm.APIInstance(
            api=self,
            api_prompt=_API_PROMPT,
            llm_context=llm_context,
            tools=[self._tool],
        )


def add_web_search(
    hass: HomeAssistant, api_ids: str | list[str] | None, web_search: WebSearchAPI
) -> llm.API | list[str]:
    """Combine the selected LLM APIs with the web search.

    If a selected API is not registered, the IDs are returned unchanged, so
    that the chat log reports the missing API in its usual way.
    """
    if not api_ids:
        return web_search
    selected = [api_ids] if isinstance(api_ids, str) else api_ids
    registered = {api.id: api for api in llm.async_get_apis(hass)}
    if any(api_id not in registered for api_id in selected):
        return selected
    return llm.MergedAPI([*(registered[api_id] for api_id in selected), web_search])


def _parse_response(response: dict[str, Any]) -> dict[str, Any]:
    """Return the answer and its sources from a conversation response.

    Raises:
        HomeAssistantError: If the response contains no answer text.
    """
    texts: list[str] = []
    sources: dict[str, str] = {}
    searched = False
    outputs = response.get("outputs")
    for output in cast(list[Any], outputs) if isinstance(outputs, list) else []:
        if not isinstance(output, dict):
            continue
        entry = cast(dict[str, Any], output)
        if entry.get("type") == "tool.execution":
            searched = True
        elif entry.get("type") == "message.output":
            content = entry.get("content")
            if text := extract_content_text(content):
                texts.append(text)
            sources.update(_extract_sources(content))
    if not texts:
        raise HomeAssistantError("The web search returned no answer")
    result: dict[str, Any] = {
        "answer": "\n".join(texts),
        "sources": [{"title": title, "url": url} for url, title in sources.items()],
    }
    if not searched and not sources:
        # The API cannot be forced to search; the chat model must not present
        # an answer from memory as a search result.
        result["warning"] = "No search was run; the answer may be outdated."
    return result


def _extract_sources(content: Any) -> dict[str, str]:
    """Return the titles of all referenced pages by URL."""
    sources: dict[str, str] = {}
    for chunk in cast(list[Any], content) if isinstance(content, list) else []:
        if not isinstance(chunk, dict):
            continue
        reference = cast(dict[str, Any], chunk)
        url = reference.get("url")
        if reference.get("type") == "tool_reference" and isinstance(url, str):
            sources[url] = str(reference.get("title") or url)
    return sources
