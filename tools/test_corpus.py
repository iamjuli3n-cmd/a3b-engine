"""Tests du corpus de code (issue #17), avec de faux projets."""

import io
import json
import tarfile

import pytest

import corpus

LANGS = {"python": "py", "rust": "rs", "cpp": "cc", "csharp": "cs", "c": "c"}


def archive(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(f"projet-abc/{name}")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


@pytest.fixture
def setup(tmp_path, monkeypatch):
    """Un projet par langage et par partie, 40 fichiers de 100 mots chacun ; un mot = un token."""
    sources = {}

    def content(repo, i):
        return " ".join(f"{repo}_{i}_{w}" for w in range(100)).encode()

    parts = {}
    for part, tokens in (("calibration", 6000), ("evaluation", 3000)):
        parts[part] = {"tokens": tokens, "sources": []}
        for lang, ext in LANGS.items():
            repo = f"{part}/{lang}"
            sources[repo] = {f"src/f{i}.{ext}": content(repo, i) for i in range(40)}
            parts[part]["sources"].append({"lang": lang, "repo": repo, "commit": "a" * 40})
    manifest = {"tokenizer": {}, "shares": {"python": 35, "rust": 35, "cpp": 12.5, "csharp": 12.5, "c": 5}, "parts": parts, "sha256": {}}
    monkeypatch.setattr(corpus, "token_counter", lambda *_: lambda text: len(text.split()))
    monkeypatch.setattr(corpus, "fetch", lambda url, cache: archive(sources["/".join(url.split("/")[3:5])]))

    def go(*args):
        (tmp_path / "m.json").write_text(json.dumps(manifest), encoding="utf-8")
        return corpus.main(["--out", str(tmp_path), "--manifest", str(tmp_path / "m.json"), *args])

    return go, manifest, sources, tmp_path


def test_construit_fige_puis_verifie(setup, capsys):
    go, manifest, sources, path = setup
    assert go("--lock") == 0
    manifest.update(json.loads((path / "m.json").read_text(encoding="utf-8")))
    text = (path / "calibration.txt").read_text(encoding="utf-8")
    assert 6000 <= len(text.split()) < 6200 and text.startswith("=== calibration/")
    assert "evaluation/" not in text
    one, two = ((path / f"evaluation-{i}.txt").read_text(encoding="utf-8") for i in (1, 2))
    assert one + two == (path / "evaluation.txt").read_text(encoding="utf-8") and two.startswith("=== ")
    assert go() == 0  # même contenu : accepté
    sources["calibration/rust"]["src/f0.rs"] += b" change"
    capsys.readouterr()
    assert go() == 1 and "n'est pas celui figé" in capsys.readouterr().out


def test_le_debut_du_texte_est_deja_melange(setup):
    go, _, _, path = setup
    go("--lock")
    start = (path / "evaluation.txt").read_text(encoding="utf-8").split("=== ")[1:21]
    langs = [p.split("/")[1] for p in start]
    assert 6 <= langs.count("python") <= 8 and 6 <= langs.count("rust") <= 8 and langs.count("c") == 1


@pytest.mark.parametrize("cause", ["projet", "fichier", "manque"])
def test_refus(setup, capsys, cause):
    go, manifest, sources, _ = setup
    if cause == "projet":
        manifest["parts"]["evaluation"]["sources"][0]["repo"] = "Calibration/Python"
        sources["Calibration/Python"] = sources["evaluation/python"]
        message = "projet présent deux fois"
    elif cause == "fichier":
        sources["evaluation/python"] = sources["calibration/python"]
        message = "un même fichier est dans les deux parties"
    else:
        sources["evaluation/c"] = {}
        message = "pas assez de code en c"
    assert go("--lock") == 1 and message in capsys.readouterr().out


def test_filtre_des_fichiers():
    ok = b"x = 1  # commentaire\n" * 30
    files = {
        "a.py": b"\xef\xbb\xbf" + ok.replace(b"\n", b"\r\n"),
        "vide.py": b"x",
        "enorme.py": b"x" * 70_000,
        "latin1.py": b"\xe9" * 500,
        "pkg/_vendor/b.py": ok,
        "doc.md": ok,
    }
    assert corpus.source_files({"lang": "python", "repo": "o/p"}, archive(files)) == [("o/p/a.py", ok.decode())]


def test_projet_prioritaire_en_entier(setup):
    go, manifest, sources, path = setup
    manifest["parts"]["evaluation"]["sources"].append({"lang": "rust", "repo": "moi/notif", "commit": "b" * 40, "first": True})
    sources["moi/notif"] = {f"m{i}.rs": b"fn main() {} // moi %d " % i * 30 for i in range(5)}
    go("--lock")
    assert (path / "evaluation.txt").read_text(encoding="utf-8").count("=== moi/notif/") == 5
