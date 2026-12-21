"""Desktop-owned loopback MCP listener and per-profile transport preferences."""

import asyncio
import logging
import socket
from contextlib import nullcontext

import uvicorn
from pydantic import BaseModel, ConfigDict, Field

import config
from core.data_migration import atomic_bytes


class MCPSettings(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    http_enabled: bool = False
    port: int = Field(default=43818, ge=1024, le=65535)
    stdio_enabled: bool = True

    @classmethod
    def load(cls):
        try:
            return cls.model_validate_json((config.get_user_data_dir() / "mcp.json").read_bytes())
        except FileNotFoundError:
            return cls()  # Existing stdio clients work without opening the app.
        except (OSError, ValueError):
            logging.getLogger(__name__).warning("Cannot read mcp.json, disabling both transports")
            return cls(stdio_enabled=False)

    def save(self):
        atomic_bytes(config.get_user_data_dir() / "mcp.json", self.model_dump_json().encode())


class _Listener(uvicorn.Server):
    def capture_signals(self):
        # Only the desktop server should own process-wide signal handling.
        return nullcontext()

    @classmethod
    async def start(cls, port):
        from soundbot_mcp import create_server

        # Pre-bind so a port conflict raises OSError instead of Uvicorn's
        # sys.exit(1). Never pick a different port behind the client's back.
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            else:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("127.0.0.1", port))
            app = create_server(port).streamable_http_app()
            listener = cls(uvicorn.Config(
                app, host="127.0.0.1", port=port, log_config=None, access_log=False,
                ws="none", lifespan="on", timeout_graceful_shutdown=3,
            ))
            listener.task = asyncio.create_task(listener.serve(sockets=[sock]))
            while not listener.started:
                if listener.task.done():
                    await listener.task
                    raise RuntimeError("MCP startup failed")
                await asyncio.sleep(0.01)
            return listener
        except BaseException:
            sock.close()
            raise

    async def stop(self):
        self.should_exit = True
        await self.task


class MCPService:
    def __init__(self, backend_port: int):
        self.backend_port = backend_port
        self.settings = MCPSettings.load()
        self.listener = None
        self.lock = asyncio.Lock()

    def status(self):
        running = self.listener is not None and not self.listener.task.done()
        return dict(**self.settings.model_dump(), running=running, backend_port=self.backend_port)

    async def start(self):
        if self.settings.http_enabled:
            try:
                self.listener = await self._listen(self.settings.port)
            except Exception:
                # An unavailable MCP port must never block desktop startup.
                logging.getLogger(__name__).exception("Cannot start SoundBot MCP")

    async def _listen(self, port):
        if port == self.backend_port:
            raise OSError("Port reserved for the desktop backend")
        return await _Listener.start(port)

    async def configure(self, settings: MCPSettings):
        async with self.lock:
            previous = self.listener
            candidate = None
            if settings.http_enabled:
                if self.status()["running"] and settings.port == self.settings.port:
                    candidate = previous
                else:
                    candidate = await self._listen(settings.port)
            # Keep the old endpoint and preferences on bind or save failure.
            try:
                settings.save()
            except OSError:
                if candidate and candidate is not previous:
                    await candidate.stop()
                raise
            self.settings, self.listener = settings, candidate
            if previous and previous is not candidate:
                await previous.stop()
            return self.status()

    async def stop(self):
        async with self.lock:
            if self.listener:
                await self.listener.stop()
                self.listener = None
