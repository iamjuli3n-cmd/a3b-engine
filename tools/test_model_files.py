"""Tests du téléchargement des poids (issue #16), avec un serveur local."""

import hashlib
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

import model_files as m

DATA = {"a.gguf": bytes(range(256)) * 40, "b.gguf": b"mtp" * 1000}


@pytest.fixture
def server(monkeypatch):
    """Sert DATA, avec ou sans reprise. `state["seen"]` : en-têtes Range reçus."""
    state = {"ranges": True, "seen": []}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            body, rng = DATA[self.path.rsplit("/", 1)[1]], self.headers.get("Range")
            state["seen"].append(rng)
            partial = rng is not None and state["ranges"]
            if partial:
                body = body[int(rng[6:-1]) :]
            self.send_response(206 if partial else 200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
    monkeypatch.setattr(m, "BASE_URL", f"http://127.0.0.1:{srv.server_port}")
    monkeypatch.setattr(m, "FILES", {n: (len(d), hashlib.sha256(d).hexdigest()) for n, d in DATA.items()})
    yield state
    srv.shutdown()


def test_telecharge_puis_ne_refait_rien(server, tmp_path):
    assert m.main([str(tmp_path)]) == 1  # rien n'est là
    assert m.main([str(tmp_path), "--download"]) == 0
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == DATA
    assert m.main([str(tmp_path), "--download"]) == 0
    assert server["seen"] == [None, None]


@pytest.mark.parametrize("ranges", [True, False])
def test_reprend_un_telechargement_interrompu(server, tmp_path, ranges):
    server["ranges"] = ranges
    (tmp_path / "a.gguf.part").write_bytes(DATA["a.gguf"][:1234])
    assert m.main([str(tmp_path), "--download"]) == 0
    assert server["seen"][0] == "bytes=1234-"
    assert (tmp_path / "a.gguf").read_bytes() == DATA["a.gguf"]


def test_detecte_un_fichier_abime(server, tmp_path, capsys):
    m.main([str(tmp_path), "--download"])
    (tmp_path / "a.gguf").write_bytes(DATA["a.gguf"][:-1] + b"x")
    (tmp_path / "b.gguf").write_bytes(DATA["b.gguf"][:-1])
    capsys.readouterr()
    assert m.main([str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert "sha256 différent" in out and "2999 octets au lieu de 3000" in out


def test_disque_trop_petit(server, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(m.shutil, "disk_usage", lambda _: type("D", (), {"free": 10})())
    assert m.main([str(tmp_path), "--download"]) == 1
    assert server["seen"] == [] and "il reste" in capsys.readouterr().out
