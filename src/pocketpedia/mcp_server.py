"""MCP 2025-06-18: newline-delimited JSON-RPC 2.0 on stdio, using the stdlib."""

import json
import sys

from . import __version__
from .retrieve import Retriever

PROTOCOL_VERSION = "2025-06-18"
TOOLS = [
    {
        "name": "wikipedia_search",
        "description": (
            "Search offline English Wikipedia for facts about specific entities, dates, numbers "
            "and quotations. Returns titled passages using retrieval v2, with a warned v1 "
            "fallback if embeddings are unavailable. Use wikipedia_read for more context. "
            "The source is the November 2023 dump; it cannot answer current-events questions."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "minLength": 1},
                "k": {"type": "integer", "minimum": 1, "maximum": 100, "default": 5},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "wikipedia_read",
        "description": (
            "Read a Wikipedia article to verify an entity's facts, quotes, dates or numbers "
            "in context. Use a title returned by search or lookup. Titles are case-insensitive. "
            "Page through long articles using next_offset; offsets count Unicode characters."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "title": {"type": "string", "minLength": 1},
                "max_chars": {"type": "integer", "minimum": 1, "default": 20000},
                "offset": {"type": "integer", "minimum": 0, "default": 0},
            },
            "required": ["title"],
            "additionalProperties": False,
        },
    },
    {
        "name": "wikipedia_lookup",
        "description": (
            "Check whether an exact Wikipedia title exists (case-insensitive), and return its "
            "canonical title and lead. Use when the entity's title is already known; use search "
            "to resolve ambiguous names before checking facts, dates, numbers or quotes."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {"title": {"type": "string", "minLength": 1}},
            "required": ["title"],
            "additionalProperties": False,
        },
    },
]


def _error(request_id, code, message):
    return {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}


def _result(request_id, result):
    return {"jsonrpc": "2.0", "id": request_id, "result": result}


class Server:
    def __init__(self, index_dir, **retriever_options):
        self.index_dir, self.options = index_dir, retriever_options
        self.retriever = None
        self.initialized = False
        self.negotiated = False

    def close(self):
        if self.retriever is not None:
            self.retriever.close()

    def call_tool(self, name, arguments):
        try:
            tool = next((tool for tool in TOOLS if tool["name"] == name), None)
            if tool is None:
                raise ValueError(f"Unknown tool: {name}")
            if not isinstance(arguments, dict):
                raise ValueError("arguments must be an object")
            schema = tool["inputSchema"]
            if set(arguments) - set(schema["properties"]):
                raise ValueError("Unexpected tool argument")
            if set(schema["required"]) - set(arguments):
                raise ValueError("Missing required tool argument")
            for key, value in arguments.items():
                rule = schema["properties"][key]
                if rule["type"] == "string":
                    if not isinstance(value, str) or not value.strip():
                        raise ValueError(f"{key} must be a nonempty string")
                elif (
                    type(value) is not int
                    or value < rule["minimum"]
                    or ("maximum" in rule and value > rule["maximum"])
                ):
                    raise ValueError(f"Invalid {key}")
            if self.retriever is None:
                self.retriever = Retriever(self.index_dir, **self.options)
            if name == "wikipedia_search":
                passages = self.retriever.search(arguments["query"], arguments.get("k", 5))
                output = {
                    "passages": [{"title": t, "text": x} for t, x in passages],
                    "retrieval": self.retriever.retrieval,
                }
                if self.retriever.retrieval == "v1":
                    output["warning"] = (
                        "v2 embeddings are unavailable; these passages use lower-recall v1 retrieval."
                    )
            elif name == "wikipedia_read":
                output = self.retriever.read(
                    arguments["title"],
                    arguments.get("max_chars", 20000),
                    arguments.get("offset", 0),
                )
            else:
                article = self.retriever.lookup(arguments["title"])
                output = {
                    "exists": article is not None,
                    **(article or {"title": arguments["title"], "lead": None}),
                }
            return {
                "content": [{"type": "text", "text": json.dumps(output, ensure_ascii=False)}],
                "structuredContent": output,
                "isError": False,
            }
        except Exception as exc:
            # The protocol stays alive even if a particular index/tool operation fails.
            print(f"pocketpedia MCP tool error: {type(exc).__name__}", file=sys.stderr)
            return {"content": [{"type": "text", "text": str(exc)}], "isError": True}

    def handle(self, message):
        if not isinstance(message, dict):
            return _error(None, -32600, "Invalid Request")
        request_id = message.get("id")
        if (
            message.get("jsonrpc") != "2.0"
            or not isinstance(message.get("method"), str)
            or (request_id is not None and type(request_id) not in (str, int))
        ):
            return _error(None, -32600, "Invalid Request")
        method, params = message["method"], message.get("params", {})
        if "id" not in message:
            if method == "notifications/initialized" and self.negotiated:
                self.initialized = True
            return None  # JSON-RPC notifications never receive a response.
        if not isinstance(params, dict):
            return _error(request_id, -32602, "params must be an object")
        if method == "ping":
            return _result(request_id, {})
        if method == "initialize":
            if self.negotiated:
                return _error(request_id, -32600, "Already initialized")
            if not isinstance(params.get("protocolVersion"), str):
                return _error(request_id, -32602, "protocolVersion is required")
            self.negotiated = True
            return _result(
                request_id,
                {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": "pocketpedia", "version": __version__},
                    "instructions": "Offline English Wikipedia, November 2023. Use titles to attribute retrieved text.",
                },
            )
        if not self.initialized:
            return _error(
                request_id, -32000, "Send initialize, then notifications/initialized first"
            )
        if method == "tools/list":
            return _result(request_id, {"tools": TOOLS})
        if method == "tools/call":
            return _result(
                request_id, self.call_tool(params.get("name"), params.get("arguments", {}))
            )
        return _error(request_id, -32601, "Method not found")


def _invalid_constant(value):
    raise ValueError(f"Invalid JSON constant: {value}")


def serve(index_dir, *, stdin=None, stdout=None, **retriever_options):
    stdin, stdout = stdin or sys.stdin, stdout or sys.stdout
    server = Server(index_dir, **retriever_options)
    try:
        for line in stdin:
            try:
                message = json.loads(line, parse_constant=_invalid_constant)
            except ValueError:
                response = _error(None, -32700, "Parse error")
            else:
                response = server.handle(message)
            if response is not None:
                stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
                stdout.flush()
    finally:
        server.close()
