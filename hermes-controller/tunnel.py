from __future__ import annotations

import asyncio
import logging
import socket
from collections import deque
from pathlib import Path

log = logging.getLogger("gpu.tunnel")


class SSHTunnel:
    """ssh -L locale -> porta del modello sull'istanza. Host e porta sono
    passati a ogni avvio, perche' cambiano tra un'accensione e l'altra."""

    def __init__(self, local_host: str, local_port: int, remote_port: int, user: str,
                 key_file: str | None, known_hosts_dir: Path) -> None:
        self.local_host, self.local_port, self.remote_port = local_host, local_port, remote_port
        self.user, self.key_file, self.known_hosts_dir = user, key_file, known_hosts_dir
        self.process: asyncio.subprocess.Process | None = None
        self.target: tuple[str, int] | None = None
        self.stderr_tail: deque[str] = deque(maxlen=20)
        self._reader: asyncio.Task | None = None

    def _command(self, host: str, port: int, instance_key: str) -> list[str]:
        self.known_hosts_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            "/usr/bin/ssh", "-N",
            "-o", "BatchMode=yes",
            "-o", "ExitOnForwardFailure=yes",
            "-o", "ServerAliveInterval=15",
            "-o", "ServerAliveCountMax=3",
            "-o", "ConnectTimeout=15",
            # una nuova istanza viene accettata al primo collegamento; poi la chiave e' verificata
            "-o", "StrictHostKeyChecking=accept-new",
            "-o", f"UserKnownHostsFile={self.known_hosts_dir / instance_key}",
            "-L", f"{self.local_host}:{self.local_port}:127.0.0.1:{self.remote_port}",
            "-p", str(port),
        ]
        if self.key_file:
            cmd += ["-i", self.key_file, "-o", "IdentitiesOnly=yes"]
        return cmd + [f"{self.user}@{host}"]

    async def _drain(self, stream: asyncio.StreamReader) -> None:
        while line := await stream.readline():
            text = line.decode(errors="replace").rstrip()
            if text:
                self.stderr_tail.append(text)
                log.debug("ssh: %s", text)

    async def start(self, host: str, port: int, instance_key: str) -> None:
        await self.stop()
        self.stderr_tail.clear()
        self.process = await asyncio.create_subprocess_exec(
            *self._command(host, port, instance_key),
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
        )
        self.target = (host, port)
        self._reader = asyncio.create_task(self._drain(self.process.stderr))
        await self._wait_listening()

    async def _wait_listening(self, timeout: float = 30.0) -> None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while loop.time() < deadline:
            if self.process is None or self.process.returncode is not None:
                code = self.process.returncode if self.process else None
                self.process = None
                raise RuntimeError(f"tunnel SSH terminato (code {code}): {' | '.join(self.stderr_tail)}")
            if self._port_open():
                return
            await asyncio.sleep(0.5)
        raise TimeoutError("tunnel SSH non in ascolto")

    def _port_open(self) -> bool:
        try:
            with socket.create_connection((self.local_host, self.local_port), timeout=1):
                return True
        except OSError:
            return False

    @property
    def running(self) -> bool:
        return self.process is not None and self.process.returncode is None

    async def stop(self) -> None:
        proc, self.process = self.process, None
        if proc is not None and proc.returncode is None:
            proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), timeout=10)
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()
        if self._reader:
            self._reader.cancel()
            self._reader = None
        self.target = None
