"""Proxy d'enregistrement de traces Claude Code (issue #8).

Claude Code envoie ses requêtes à `ANTHROPIC_BASE_URL`. On le fait pointer sur ce
proxy local, qui :
- transmet chaque requête **à l'identique** (méthode, chemin, corps, en-têtes)
  à l'API amont (https://api.anthropic.com par défaut) ;
- renvoie la réponse au fil de l'eau (streaming SSE conservé) ;
- ajoute une ligne JSON par échange dans un fichier `traces/*.jsonl`.

Chaque ligne contient le corps brut de la requête (base64, pour un rejeu à l'octet
près) et son sha256, les morceaux de la réponse avec leur horodatage (utile pour le
TTFT de l'API réelle) et les en-têtes. **Les en-têtes d'authentification
(`authorization`, `x-api-key`, cookies…) sont remplacés par `<redacted>` : ils
ne sont jamais écrits sur le disque.**

Les traces contiennent tes prompts et ton code : le dossier `traces/` est dans
`.gitignore`, ne le publie pas.

Usage :
    python tools/trace_proxy.py [--port 8787] [--upstream https://api.anthropic.com] [--out traces]
puis, dans un autre terminal :
    ANTHROPIC_BASE_URL=http://127.0.0.1:8787 claude          (bash)
    $env:ANTHROPIC_BASE_URL="http://127.0.0.1:8787"; claude  (PowerShell)
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import json
import os
import time
from datetime import datetime, timezone

try:  # vérifier le TLS avec le magasin de certificats de l'OS (antivirus/proxy qui inspecte HTTPS)
    import truststore

    truststore.inject_into_ssl()
except ImportError:
    pass

from aiohttp import ClientSession, ClientTimeout, web

CLIENT = web.AppKey("client", ClientSession)

SECRET_HEADERS = {"authorization", "x-api-key", "cookie", "set-cookie", "proxy-authorization"}
# en-têtes « hop-by-hop » ou recalculés par aiohttp : on ne les recopie pas
HOP_HEADERS = {"host", "content-length", "transfer-encoding", "connection", "keep-alive",
               "upgrade", "te", "trailer", "proxy-connection", "accept-encoding"}


def redact(headers) -> dict:
    return {k: ("<redacted>" if k.lower() in SECRET_HEADERS else v) for k, v in headers.items()}


class Recorder:
    def __init__(self, out_dir: str):
        os.makedirs(out_dir, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.path = os.path.join(out_dir, f"trace-{stamp}.jsonl")
        self.n = 0
        self.lock = asyncio.Lock()

    async def write(self, rec: dict):
        async with self.lock:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def make_app(upstream: str, recorder: Recorder) -> web.Application:
    upstream = upstream.rstrip("/")

    async def on_startup(app):
        # pas de timeout global : une réponse en streaming peut durer plusieurs minutes
        app[CLIENT] = ClientSession(timeout=ClientTimeout(total=None, sock_connect=30), auto_decompress=False)

    async def on_cleanup(app):
        await app[CLIENT].close()

    async def handle(req: web.Request) -> web.StreamResponse:
        recorder.n += 1
        idx = recorder.n
        t0 = time.perf_counter()
        body = await req.read()
        rec = {
            "index": idx,
            "time_utc": datetime.now(timezone.utc).isoformat(),
            "method": req.method,
            "path": req.path_qs,
            "request": {
                "headers": redact(req.headers),
                "body_b64": base64.b64encode(body).decode(),
                "body_sha256": hashlib.sha256(body).hexdigest(),
                "body_len": len(body),
            },
        }
        fwd_headers = {k: v for k, v in req.headers.items() if k.lower() not in HOP_HEADERS}
        # réponse non compressée : la trace reste lisible (le corps de la requête, lui, est intact)
        fwd_headers["Accept-Encoding"] = "identity"
        chunks = []
        resp = None
        try:
            async with req.app[CLIENT].request(req.method, upstream + req.path_qs,
                                                 headers=fwd_headers, data=body) as up:
                resp = web.StreamResponse(status=up.status, headers={
                    k: v for k, v in up.headers.items() if k.lower() not in HOP_HEADERS})
                await resp.prepare(req)
                async for chunk in up.content.iter_any():
                    chunks.append({"t": round(time.perf_counter() - t0, 6), "b64": base64.b64encode(chunk).decode()})
                    await resp.write(chunk)
                await resp.write_eof()
                rec["response"] = {"status": up.status, "headers": redact(up.headers),
                                   "chunks": chunks, "t_end": round(time.perf_counter() - t0, 6)}
        except Exception as e:  # on enregistre aussi les échecs : 100 % des échanges
            rec["error"] = f"{type(e).__name__}: {e}"
            rec["response"] = {"chunks": chunks, "t_end": round(time.perf_counter() - t0, 6)}
            await recorder.write(rec)
            if resp is None:
                return web.Response(status=502, text=f"trace_proxy: amont injoignable ({e})")
            raise
        await recorder.write(rec)
        return resp

    app = web.Application(client_max_size=1 << 30)
    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    app.router.add_route("*", "/{tail:.*}", handle)
    return app


def main(argv=None):
    ap = argparse.ArgumentParser(description="Proxy d'enregistrement de traces Claude Code.")
    ap.add_argument("--port", type=int, default=8787)
    ap.add_argument("--upstream", default="https://api.anthropic.com")
    ap.add_argument("--out", default="traces")
    a = ap.parse_args(argv)
    rec = Recorder(a.out)
    print(f"trace_proxy : http://127.0.0.1:{a.port} -> {a.upstream}")
    print(f"enregistrement dans {rec.path} (Ctrl+C pour arrêter)")
    web.run_app(make_app(a.upstream, rec), host="127.0.0.1", port=a.port, print=None)


if __name__ == "__main__":
    main()
