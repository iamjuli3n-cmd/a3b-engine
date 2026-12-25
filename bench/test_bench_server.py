"""Tests du bench de serveur (issue #15), avec un faux serveur aux temps connus."""

import base64
import hashlib
import json
import sys
from pathlib import Path

import pytest

import bench_server as b

FAKE = r'''
import json, signal, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
opt = json.loads(sys.argv[1])
port = int(sys.argv[sys.argv.index("--port") + 1])
if opt.get("crash"): sys.exit(3)
calls = 0
class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass
    def send(self, obj, code=200):
        data = json.dumps(obj).encode()
        self.send_response(code); self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)
    def do_GET(self):
        self.send({"status": "ok"} if self.path == "/health" else {"build_info": "faux-1", "default_generation_settings": {"n_ctx": opt.get("n_ctx", 4096)}})
    def do_POST(self):
        global calls
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/tokenize": return self.send({"tokens": [ord(c) for c in body["content"]]})
        if self.path == "/completion":
            n, k = len(body["prompt"]), body["n_predict"]
            assert body["cache_prompt"] is False and body["ignore_eos"] is True and body["temperature"] == 0
            ms = opt["decode_ms"][min(calls, len(opt["decode_ms"]) - 1)]; calls += 1
            time.sleep((n * 0.1 + ms) / 1e3)
            t = {"prompt_n": n - opt.get("cached", 0), "prompt_ms": n * 0.1, "predicted_n": k, "predicted_ms": ms}
            if "draft" in opt: t["draft_n"], t["draft_n_accepted"] = opt["draft"]
            return self.send({"timings": t, "tokens": [1] * k if opt.get("loop") else list(range(k))})
        if len(body["messages"][0]["content"]) > 50: return self.send({"error": "contexte"}, 400)
        self.send_response(200)
        if opt.get("chunked", True): self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        for event, wait in (("message_start", 0.15), ("content_block_delta", 5)):
            data = f"event: {event}\ndata: {{}}\n\n".encode()
            self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data)); self.wfile.flush(); time.sleep(wait)
srv = ThreadingHTTPServer(("127.0.0.1", port), H); srv.daemon_threads = True
def stop(*_): raise KeyboardInterrupt
signal.signal(getattr(signal, "SIGBREAK", signal.SIGINT), stop)
try: srv.serve_forever(poll_interval=0.05)
except KeyboardInterrupt: print("llama_moe_cache: ubatch <= 8: hits = 90, misses = 10 (0 on the CPU), hit rate = 90.00%, uploaded = 1.00 MiB", flush=True)
'''


@pytest.fixture
def run(tmp_path, monkeypatch, capsys):
    """Lance le bench contre le faux serveur ; renvoie (code, sortie, résultat JSON)."""
    monkeypatch.setattr(b.machine, "gpu", lambda: {"name": "NVIDIA GeForce RTX 5060 Ti", "memory.used": "100"})
    monkeypatch.setattr(b.machine, "bench_warnings", lambda: [])
    (tmp_path / "fake.py").write_text(FAKE, encoding="utf-8")
    (tmp_path / "p.txt").write_text("abcdefghij" * 30, encoding="utf-8")

    def go(opt, *extra):
        out = tmp_path / "r.json"
        args = ["--name", "faux", "--prompt", str(tmp_path / "p.txt"), "--depth", "100", "200", "--runs", "3", "--n-predict", "21"]
        code = b.main([*args, "--out", str(out), *extra, "--", sys.executable, str(tmp_path / "fake.py"), json.dumps(opt)])
        return code, capsys.readouterr().out, json.loads(out.read_text(encoding="utf-8")) if out.is_file() else None

    return go


def write_trace(path: Path, contents: list[str]) -> str:
    with open(path, "w", encoding="utf-8") as f:
        for i, c in enumerate(contents, 1):
            body = json.dumps({"stream": True, "messages": [{"role": "user", "content": c}]}).encode()
            req = {"headers": {}, "body_b64": base64.b64encode(body).decode(), "body_sha256": hashlib.sha256(body).hexdigest()}
            f.write(json.dumps({"index": i, "method": "POST", "path": "/v1/messages?beta=true", "request": req}) + "\n")
        f.write(json.dumps({"index": 99, "method": "GET", "path": "/v1/models", "request": {}}) + "\n")
    return str(path)


def test_mesure_complete(run, tmp_path):
    trace = write_trace(tmp_path / "t.jsonl", ["court", "encore", "x" * 60])
    # premier appel = chauffe, lente et jetée ; puis 100, 200, 100, 200, 100, 200 tokens
    code, out, r = run({"decode_ms": [500, 100, 200, 101, 200, 99, 200], "draft": [10, 7]}, "--trace", trace)
    assert code == 0
    assert r["depths"]["100"]["decode_tps"] == pytest.approx(200)  # 20 tokens (le 1er est gratuit) en 100 ms
    assert r["depths"]["200"]["decode_tps"] == pytest.approx(100)
    assert r["depths"]["100"]["prefill_tps"] == pytest.approx(10000)
    assert r["depths"]["100"]["draft_acceptance"] == pytest.approx(0.7)
    assert r["cache_hit_rate"] == 0.9  # écrit par le serveur seulement s'il est arrêté proprement
    assert (r["ttft"]["requests"], r["ttft"]["without_token"]) == (3, 1)
    assert 0.15 <= r["ttft"]["median_s"] < 1.5  # ni le premier octet (0 s), ni la fin (5 s)
    assert "1 requêtes sur 3 sans token" in out
    row = out.strip().splitlines()[-1]
    assert row.count(" | ") == 9 and "faux-1" in row and "décodage à 200 : 100.0" in row


def test_colonnes_32k_et_64k():
    s = {"decode_tps": 50.0, "decode_tps_spread": 0.01, "prefill_tps": 900.0, "prefill_tps_spread": 0, "draft_acceptance": None}
    r = {"date": "d", "build": "x", "name": "a|b", "runs": 5, "vram_mib": 14336, "ttft": None, "cache_hit_rate": None}
    row = b.markdown_row(r | {"depths": {"65536": s | {"decode_tps": 40.0}, "32768": s}})
    assert row == "| d | x | a\\|b | 50.0 | 40.0 | 900 | — | 14.0 Gio | — | 5 runs, dispersion 1.0% ; prefill à 32K |"


def test_alerte_dispersion_et_boucle(run):
    code, out, _ = run({"decode_ms": [100, 100, 100, 110, 100, 100, 100], "loop": True})
    assert code == 0 and "dispersion de 9.1%" in out and "tourne en boucle" in out


@pytest.mark.parametrize(
    ("opt", "message"),
    [
        ({"decode_ms": [1], "crash": True}, "s'est arrêté (code 3)"),
        ({"decode_ms": [1], "n_ctx": 210}, "contexte de 210 tokens, il en faut 221"),
        ({"decode_ms": [1], "cached": 30}, "70 tokens lus"),  # le serveur a réutilisé un préfixe
    ],
)
def test_refus(run, opt, message):
    code, out, r = run(opt)
    assert code == 1 and message in out and r is None


def test_refuse_un_flux_ou_le_premier_token_n_est_pas_mesurable(run, tmp_path):
    code, out, _ = run({"decode_ms": [1], "chunked": False}, "--trace", write_trace(tmp_path / "t.jsonl", ["court"]))
    assert code == 1 and "non mesurable" in out


def test_texte_trop_court_et_port_impose(run, tmp_path, capsys):
    code, out, _ = run({"decode_ms": [1]}, "--depth", "1000")
    assert code == 1 and "300 tokens, il en faut 1000" in out
    args = ["--name", "x", "--prompt", str(tmp_path / "p.txt"), "--out", str(tmp_path / "z.json"), "--", "serveur", "--port", "1"]
    assert b.main(args) == 1 and "choisis par le bench" in capsys.readouterr().out


def test_moyenne_des_textes_est_ponderee_par_le_temps():
    base = {"prefill_tps": 1.0, "repeat_rate": 0, "clock_gap": 0}
    runs = [base | {"prompt": p, "decode_tps": v} for p, v in ((0, 100.0), (1, 25.0))]
    assert b.summarize(runs)["decode_tps"] == pytest.approx(40)  # 2 n tokens en n/100 + n/25 s
