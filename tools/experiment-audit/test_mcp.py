"""Integration test with the real MCP stdio client."""
import asyncio
import sys
import tempfile
import unittest
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

HERE = Path(__file__).resolve().parent


class TestStdio(unittest.TestCase):
    def test_client(self):
        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(self.exercise(Path(tmp)))

    async def exercise(self, tmp):
        root = tmp / "allowed"
        data = root / "data"
        data.mkdir(parents=True)
        for f in (HERE / "examples").glob("*.csv"):
            (data / f.name).write_text(f.read_text().replace("001", "PRIVATE_ID"))
        outside = tmp / "outside.csv"
        outside.write_bytes((data / "folds.csv").read_bytes())
        (root / "link.csv").symlink_to(outside)
        (root / "jump").symlink_to(tmp, target_is_directory=True)
        params = StdioServerParameters(command=sys.executable, args=[
            "-B", str(HERE / "scripts/mcp_stdio.py"), "--root", str(root)])
        async with stdio_client(params) as streams, ClientSession(*streams) as client:
            await client.initialize()
            self.assertEqual([t.name for t in (await client.list_tools()).tools], ["audit_folds"])

            async def check(path, expected, **extra):
                result = await client.call_tool("audit_folds", dict(manifest=path, folds=2, **extra))
                for secret in (str(tmp), str(HERE), "PRIVATE_ID", path):
                    self.assertNotIn(secret, result.model_dump_json())
                self.assertFalse(result.isError)
                self.assertEqual(result.structuredContent["status"], expected)
                return result.structuredContent

            good = "data/folds.csv"
            report = await check(good, "pass", oof="data/oof.csv", classes=["cat", "dog"])
            self.assertEqual(report["oof_samples"], 4)
            leak = await check("data/leak.csv", "fail")
            self.assertEqual(leak["issues"], {"manifest_group_crosses_folds": 1})
            for bad in ("../outside.csv", str(outside), "link.csv", "jump/outside.csv",
                        "data/../data/folds.csv", "data/*.csv", "missing.csv"):
                await check(bad, "error")
            await check(good, "error", oof="link.csv", classes=["cat", "dog"])
            await check(good, "error", oof=str(outside))
            await check(good, "pass")


if __name__ == "__main__":
    unittest.main()
