"""Optional local Linux stdio adapter for Experiment Audit."""
import argparse
import asyncio
import os
import stat
from contextlib import ExitStack

from jsonschema import Draft202012Validator
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool

from audit import InputError, audit

SCHEMA = {
    "type": "object", "required": ["manifest", "folds"], "additionalProperties": False,
    "properties": {
        "manifest": {"type": "string"},
        "folds": {"type": "integer", "minimum": 2, "maximum": 1000000},
        "oof": {"type": "string"},
        "classes": {"type": "array", "minItems": 2, "uniqueItems": True,
                    "items": {"type": "string", "minLength": 1}},
    },
    "dependentRequired": {"oof": ["classes"], "classes": ["oof"]},
}
VALIDATOR = Draft202012Validator(SCHEMA)
DIRECTORY = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW


class LocalCSV:
    def __init__(self, root, name):
        self.root = root
        self.parts = name.split("/")
        if (not name.endswith(".csv") or not name.isprintable() or
                any(c in name for c in "\\:*?[]") or
                any(p in ("", ".", "..") for p in self.parts)):
            raise ValueError

    def open(self, **kwargs):
        # Pin each directory until the final descriptor is open.
        with ExitStack() as stack:
            parent = self.root
            for component in self.parts[:-1]:
                parent = os.open(component, DIRECTORY, dir_fd=parent)
                stack.callback(os.close, parent)
            flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_NOCTTY
            fd = os.open(self.parts[-1], flags, dir_fd=parent)
            try:
                info = os.fstat(fd)
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                    raise ValueError
                return os.fdopen(fd, "r", **kwargs)
            except BaseException:
                os.close(fd)
                raise


async def serve(root):
    server = Server("experiment-audit")

    @server.list_tools()
    async def tools():
        return [Tool(name="audit_folds", inputSchema=SCHEMA,
                     description="Read relative CSV paths under the configured root. "
                     "Supply oof and ordered classes together. Returns pass, fail or error.")]

    # Validate locally so SDK schema diagnostics cannot echo client input.
    @server.call_tool(validate_input=False)
    async def call(name, arguments):
        if name != "audit_folds" or not VALIDATOR.is_valid(arguments):
            return {"status": "error", "reason": "invalid_arguments"}
        labels = arguments.get("classes")
        if labels and any(c.strip() != c or not c.isprintable() for c in labels):
            return {"status": "error", "reason": "invalid_arguments"}
        try:
            args = argparse.Namespace(
                manifest=LocalCSV(root, arguments["manifest"]), folds=int(arguments["folds"]),
                oof=LocalCSV(root, arguments["oof"]) if labels else None, classes=labels)
            return audit(args)
        except (OSError, InputError, ValueError):
            return {"status": "error", "reason": "unavailable_or_invalid_csv"}

    async with stdio_server() as (reader, writer):
        await server.run(reader, writer, server.create_initialization_options())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    try:
        directory = os.open(parser.parse_args().root, DIRECTORY)
    except OSError:
        parser.error("unavailable root")
    try:
        asyncio.run(serve(directory))
    finally:
        os.close(directory)
