"""Rejoue des requêtes d'une trace enregistrée par trace_proxy.py (issue #8).

Le corps est renvoyé **à l'octet près** (décodé depuis le base64 de la trace), avec
la même méthode et le même chemin. Les en-têtes secrets n'ayant pas été
enregistrés, l'authentification éventuelle se passe par `--header`.

Sert plus tard à mesurer le TTFT de notre serveur et de llama-server en rejouant
une vraie session (M0.3, M4.2).

Usage :
    python tools/trace_replay.py traces/trace-XXX.jsonl --index 1 --target http://127.0.0.1:8080
    python tools/trace_replay.py traces/trace-XXX.jsonl --list
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import sys
import time

import requests

SKIP = {"host", "content-length", "transfer-encoding", "connection", "accept-encoding"}


def load(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def request_body(rec: dict) -> bytes:
    body = base64.b64decode(rec["request"]["body_b64"])
    if hashlib.sha256(body).hexdigest() != rec["request"]["body_sha256"]:
        raise ValueError(f"requête {rec['index']} : sha256 du corps incohérent, trace corrompue")
    return body


def replay(rec: dict, target: str, extra_headers: dict | None = None, timeout: float = 600) -> dict:
    """Renvoie la requête et mesure le temps jusqu'au premier octet et jusqu'à la fin."""
    body = request_body(rec)
    headers = {k: v for k, v in rec["request"]["headers"].items()
               if k.lower() not in SKIP and v != "<redacted>"}
    headers.update(extra_headers or {})
    t0 = time.perf_counter()
    with requests.request(rec["method"], target.rstrip("/") + rec["path"], data=body,
                          headers=headers, stream=True, timeout=timeout) as r:
        first = None
        n = 0
        for chunk in r.iter_content(chunk_size=None):
            if chunk and first is None:
                first = time.perf_counter() - t0
            n += len(chunk)
        return {"index": rec["index"], "status": r.status_code, "t_first_byte": first,
                "t_total": time.perf_counter() - t0, "bytes": n, "body_sha256": hashlib.sha256(body).hexdigest()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("trace")
    ap.add_argument("--list", action="store_true", help="liste les requêtes de la trace")
    ap.add_argument("--index", type=int, action="append", help="requête(s) à rejouer (1 = la première)")
    ap.add_argument("--target", default="http://127.0.0.1:8080")
    ap.add_argument("--header", action="append", default=[], help="en-tête à ajouter, « Nom: valeur »")
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")

    recs = load(a.trace)
    if a.list:
        for r in recs:
            st = r.get("response", {}).get("status", r.get("error", "?"))
            print(f"{r['index']:4d}  {r['method']} {r['path']}  corps {r['request']['body_len']:,} o  -> {st}")
        return 0
    extra = dict(h.split(":", 1) for h in a.header)
    extra = {k.strip(): v.strip() for k, v in extra.items()}
    by_idx = {r["index"]: r for r in recs}
    for i in a.index or [1]:
        print(json.dumps(replay(by_idx[i], a.target, extra)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
