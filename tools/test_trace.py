"""Tests du proxy d'enregistrement et du rejeu (issue #8).

Un faux serveur « amont » imite l'API (réponse SSE en plusieurs morceaux) ; on
passe par le proxy, puis on vérifie la trace et le rejeu à l'octet près.
"""

import asyncio
import base64
import hashlib
import json
import os
import socket
import threading
import time

import requests
from aiohttp import web

from trace_proxy import Recorder, make_app
from trace_replay import load, replay

SSE = [b'event: message_start\ndata: {"type":"message_start"}\n\n',
       b'event: content_block_delta\ndata: {"delta":{"text":"Bonjour"}}\n\n',
       b'event: message_stop\ndata: {"type":"message_stop"}\n\n']


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Servers:
    """Lance l'amont factice et le proxy dans une boucle asyncio, dans un thread."""

    def __init__(self, out_dir):
        self.received = []  # corps reçus par l'amont, octet par octet
        self.up_port, self.px_port = free_port(), free_port()
        self.recorder = Recorder(str(out_dir))
        self.loop = asyncio.new_event_loop()
        self.ready = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    async def _upstream(self, req):
        self.received.append({"body": await req.read(), "headers": dict(req.headers), "path": req.path_qs})
        resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
        await resp.prepare(req)
        for c in SSE:
            await resp.write(c)
            await asyncio.sleep(0.01)
        await resp.write_eof()
        return resp

    async def _start(self):
        up = web.Application()
        up.router.add_route("*", "/{tail:.*}", self._upstream)
        self.runners = [web.AppRunner(up), web.AppRunner(make_app(f"http://127.0.0.1:{self.up_port}", self.recorder))]
        for r, port in zip(self.runners, (self.up_port, self.px_port)):
            await r.setup()
            await web.TCPSite(r, "127.0.0.1", port).start()

    def _run(self):
        asyncio.set_event_loop(self.loop)
        self.loop.run_until_complete(self._start())
        self.ready.set()
        self.loop.run_forever()

    def __enter__(self):
        self.thread.start()
        self.ready.wait(10)
        return self

    def __exit__(self, *exc):
        async def stop():
            for r in self.runners:
                await r.cleanup()
        asyncio.run_coroutine_threadsafe(stop(), self.loop).result(10)
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(10)


BODY = json.dumps({"model": "x", "stream": True, "messages": [{"role": "user", "content": "é 漢字 🙂"}]},
                  ensure_ascii=False).encode()


def test_proxy_transmet_et_enregistre(tmp_path):
    with Servers(tmp_path / "traces") as s:
        r = requests.post(f"http://127.0.0.1:{s.px_port}/v1/messages?beta=true", data=BODY,
                          headers={"x-api-key": "sk-SECRET", "Authorization": "Bearer SECRET",
                                   "anthropic-version": "2023-06-01", "content-type": "application/json"})
        r2 = requests.get(f"http://127.0.0.1:{s.px_port}/v1/models")
    # la réponse SSE arrive intacte au client
    assert r.status_code == 200 and r.content == b"".join(SSE) and r2.status_code == 200
    # l'amont a reçu le corps à l'octet près, et l'authentification (le proxy ne la retire pas en vol)
    assert s.received[0]["body"] == BODY and s.received[0]["path"] == "/v1/messages?beta=true"
    assert s.received[0]["headers"]["x-api-key"] == "sk-SECRET"

    recs = load(s.recorder.path)
    assert [x["index"] for x in recs] == [1, 2]  # 100 % des échanges
    rec = recs[0]
    assert base64.b64decode(rec["request"]["body_b64"]) == BODY
    assert rec["request"]["body_sha256"] == hashlib.sha256(BODY).hexdigest()
    assert b"".join(base64.b64decode(c["b64"]) for c in rec["response"]["chunks"]) == b"".join(SSE)
    assert rec["response"]["status"] == 200
    # aucun secret sur le disque
    raw = open(s.recorder.path, encoding="utf-8").read()
    assert "SECRET" not in raw
    assert rec["request"]["headers"]["x-api-key"] == "<redacted>"


def first_record(path, timeout=10):
    """Le proxy écrit l'échange juste après avoir fini de répondre : le client peut arriver avant."""
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if os.path.exists(path) and open(path, "rb").read().endswith(b"\n"):
            return load(path)[0]
        time.sleep(0.01)
    raise AssertionError("aucun échange enregistré")


def test_rejeu_corps_identique_a_l_octet(tmp_path):
    with Servers(tmp_path / "traces") as s:
        requests.post(f"http://127.0.0.1:{s.px_port}/v1/messages", data=BODY,
                      headers={"content-type": "application/json", "x-api-key": "sk-SECRET"})
        rec = first_record(s.recorder.path)
        # on rejoue la requête n°1 directement vers l'amont factice
        out = replay(rec, f"http://127.0.0.1:{s.up_port}")
    assert out["status"] == 200 and out["t_first_byte"] is not None
    assert s.received[1]["body"] == s.received[0]["body"] == BODY
    assert "x-api-key" not in {k.lower() for k in s.received[1]["headers"]}  # secret non rejoué


def test_amont_injoignable_enregistre_l_erreur(tmp_path):
    rec = Recorder(str(tmp_path / "traces"))
    port = free_port()

    async def go():
        runner = web.AppRunner(make_app(f"http://127.0.0.1:{free_port()}", rec))  # personne n'écoute
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", port).start()
        loop = asyncio.get_running_loop()
        r = await loop.run_in_executor(None, lambda: requests.post(f"http://127.0.0.1:{port}/v1/messages", data=b"{}"))
        await runner.cleanup()
        return r

    r = asyncio.run(go())
    assert r.status_code == 502
    recs = load(rec.path)
    assert len(recs) == 1 and "error" in recs[0]
