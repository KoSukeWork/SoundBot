"""Exercise both MCP transports and project isolation against disposable libraries."""

import json
import os
from pathlib import Path
import socket
import sys
import tempfile
import unittest
from unittest import mock

import httpx
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client
from mcp.server.fastmcp.exceptions import ToolError


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
os.environ.setdefault("SOUNDBOT_USER_DATA_DIR", str(ROOT / ".test-data" / "mcp-config"))

import main
from core.database import AudioFileRecord, DatabaseManager
from core.mcp_service import MCPService, MCPSettings

# FastMCP configures the root logger at construction. Keep the test runner's
# handlers intact when this module is imported during discovery.
with mock.patch("logging.basicConfig"):
    import soundbot_mcp


class SoundBotMCPTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = self.root / "音效 % #"
        (self.root / "user_config.json").write_text(
            json.dumps({"dataDir": str(self.data)}), encoding="utf-8"
        )
        self.enterContext(mock.patch.dict(os.environ, {
            "SOUNDBOT_USER_DATA_DIR": tmp.name, "SOUNDBOT_DATA_DIR": "",
        }))
        self.db = DatabaseManager(str(self.data / "db" / "soundmind.db"))
        self.addCleanup(self.db._get_connection().close)
        self.db.create_project("second", "音效")
        sound = AudioFileRecord(
            path=str(self.root / "tone_100%.wav"), filename="tone_100%.wav",
            duration=0.35, sample_rate=48000, channels=2, tags=json.dumps(["雨滴"]),
        )
        self.other_id = self.db.upsert_file(sound, "default")
        self.file_id = self.db.upsert_file(sound, "second")
        self.db.upsert_file(
            AudioFileRecord(path=str(self.root / "tone.wav"), filename="tone.wav"), "second"
        )

    async def test_stdio_reads_migrated_library_without_recovering_live_jobs(self):
        job_id = self.db.create_job("second", "file_import", 1)
        self.db.update_job(job_id, state="running")
        params = StdioServerParameters(
            command=sys.executable, args=[str(ROOT / "backend" / "main.py"), "--mcp"],
            env=dict(os.environ),
        )
        async with stdio_client(params) as streams, ClientSession(*streams) as client:
            self.assertEqual((await client.initialize()).serverInfo.name, "SoundBot")
            tools = {tool.name: tool for tool in (await client.list_tools()).tools}
            self.assertTrue(tools["search_sounds"].annotations.readOnlyHint)
            self.assertFalse(tools["update_sound_tags"].annotations.readOnlyHint)
            result = await client.call_tool("list_projects", {})
            counts = {p["project_id"]: p["file_count"] for p in result.structuredContent["projects"]}
            self.assertEqual(counts, {"default": 1, "second": 2})

            args = {"project_id": "second", "page_size": 1, "mode": "keyword"}
            first = (await client.call_tool("search_sounds", args)).structuredContent
            second = (await client.call_tool("search_sounds", {**args, "page": 2})).structuredContent
            self.assertTrue(first["has_more"])
            self.assertFalse(second["has_more"])
            self.assertNotEqual(first["results"], second["results"])
            matched = await client.call_tool("search_sounds", {
                **args, "query": "雨滴 _100%", "format": ".WAV", "max_duration": 1, "channels": 2,
            })
            sound, = matched.structuredContent["results"]
            self.assertEqual(sound["file_id"], self.file_id)
            self.assertEqual(sound["tags"], ["雨滴"])
            self.assertNotIn("peaks", sound)
            wrong = {"file_id": self.file_id, "project_id": "default"}
            self.assertTrue((await client.call_tool("get_sound", wrong)).isError)
            self.assertTrue((await client.call_tool("search_sounds", {"page_size": 5000})).isError)
            job = await client.call_tool("get_job", {"job_id": job_id})
            self.assertEqual(job.structuredContent["state"], "running")
            MCPSettings(stdio_enabled=False).save()
            self.assertFalse((await client.list_tools()).tools)
            self.assertTrue((await client.call_tool("list_projects", {})).isError)
            MCPSettings(stdio_enabled=True).save()
            self.assertFalse((await client.call_tool("list_projects", {})).isError)

    @staticmethod
    def free_port():
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            return sock.getsockname()[1]

    async def test_desktop_settings_require_control_token_and_validate_port(self):
        service = MCPService(43817)
        self.addAsyncCleanup(service.stop)
        self.enterContext(mock.patch.dict(os.environ, {"SOUNDBOT_CONTROL_TOKEN": "test-control"}))
        self.enterContext(mock.patch.object(main.app.state, "mcp", service, create=True))
        route = "/api/v1/system/mcp"
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://test") as client:
            self.assertEqual((await client.post(route)).status_code, 403)
            self.assertEqual((await client.post(route, json={"http_enabled": True})).status_code, 403)
            client.headers["X-SoundBot-Control"] = "test-control"
            status = (await client.post(route)).json()
            self.assertFalse(status["running"])
            self.assertTrue(status["stdio_enabled"])
            for port in (0, 1023, 65536, 43818.5, "43818", True):
                self.assertEqual((await client.post(route, json={"port": port})).status_code, 422)
            conflict = await client.post(route, json={"http_enabled": True, "port": 43817})
            self.assertEqual(conflict.status_code, 409)
            self.assertEqual((await client.post(route)).json(), status)

    async def test_streamable_http_rebind_restart_and_stop(self):
        service = MCPService(43817)
        self.addAsyncCleanup(service.stop)
        await service.start()
        self.assertFalse(service.status()["running"])
        port = self.free_port()
        settings = MCPSettings(http_enabled=True, port=port, stdio_enabled=False)
        self.assertTrue((await service.configure(settings))["running"])
        url = f"http://127.0.0.1:{port}/mcp"
        with socket.socket() as busy:
            busy.bind(("127.0.0.1", 0))
            busy.listen()
            with self.assertRaises(OSError):
                await service.configure(MCPSettings(http_enabled=True, port=busy.getsockname()[1]))
            self.assertEqual(MCPSettings.load(), settings)
        async with httpx.AsyncClient(trust_env=False) as client:
            for headers, expected in [({"Origin": "https://untrusted.invalid"}, 403), ({"Host": "untrusted.invalid"}, 421)]:
                self.assertEqual((await client.post(url, headers=headers, json={})).status_code, expected)
            async with streamable_http_client(url, http_client=client) as streams:
                async with ClientSession(*streams[:2]) as session:
                    await session.initialize()
                    self.assertEqual(len((await session.list_tools()).tools), 8)
                    result = await session.call_tool("list_projects", {})
                    self.assertEqual(len(result.structuredContent["projects"]), 2)
            new_port = self.free_port()
            with mock.patch.object(MCPSettings, "save", side_effect=PermissionError), self.assertRaises(PermissionError):
                await service.configure(MCPSettings(http_enabled=True, port=new_port))
            self.assertEqual(service.status()["port"], port)
            await service.configure(MCPSettings(http_enabled=True, port=new_port))
            with self.assertRaises(httpx.ConnectError):
                await client.post(url, json={})
            await service.stop()
            restored = MCPService(43817)
            self.addAsyncCleanup(restored.stop)
            await restored.start()
            self.assertTrue(restored.status()["running"])
            self.assertEqual(restored.status()["port"], new_port)
            self.assertFalse((await restored.configure(MCPSettings(port=new_port)))["running"])
            with self.assertRaises(httpx.ConnectError):
                await client.post(f"http://127.0.0.1:{new_port}/mcp", json={})

    async def test_tag_edit_uses_file_id_and_refreshes_only_its_project(self):
        self.enterContext(mock.patch.object(main, "get_db_manager", return_value=self.db))
        self.enterContext(mock.patch.object(main.config, "CURRENT_PROJECT_ID", "default"))
        client = httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app))
        self.enterContext(mock.patch.object(soundbot_mcp.httpx, "AsyncClient", return_value=client))
        indexer = mock.Mock()
        indexer.upsert_metadata = mock.AsyncMock(return_value={"indexed": 1})
        indexer.get_manifest.return_value = {}
        self.enterContext(mock.patch.object(main, "_get_active_text_indexer", return_value=indexer))
        result = await soundbot_mcp.update_sound_tags("second", self.file_id, ["rain", "雨滴"])
        self.assertEqual(result["tags"], ["雨滴", "rain"])
        self.assertEqual(self.db.get_job(result["job_id"])["state"], "completed")
        self.assertEqual(self.db.get_file_by_uuid(self.other_id, "default").get_tags(), ["雨滴"])
        indexer.upsert_metadata.assert_awaited_once()
        document, = indexer.upsert_metadata.await_args.args[0]
        self.assertEqual((document["project_id"], document["file_id"]), ("second", self.file_id))

    async def test_tag_edit_rolls_back_if_job_creation_fails(self):
        with (
            mock.patch.object(main, "get_db_manager", return_value=self.db),
            mock.patch.object(self.db, "create_job", side_effect=RuntimeError("job failed")),
            self.assertRaisesRegex(RuntimeError, "job failed"),
        ):
            await main.update_project_file_tags(
                "second", self.file_id, main.schemas.TagEditRequest(tags=[], mode="replace"),
                main.BackgroundTasks(),
            )
        self.assertEqual(self.db.get_file_by_uuid(self.file_id, "second").get_tags(), ["雨滴"])

    async def test_another_profile_never_receives_an_import(self):
        methods = []

        def respond(request):
            methods.append(request.method)
            return httpx.Response(200, json={"data_dir": str(self.root / "other")})

        client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
        with mock.patch.object(soundbot_mcp.httpx, "AsyncClient", return_value=client):
            with self.assertRaises(ToolError):
                await soundbot_mcp.import_sounds("second", folder_path=str(self.root))
        self.assertEqual(methods, ["GET"])
