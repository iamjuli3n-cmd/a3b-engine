"""Spéculatif par n-gram (« prompt lookup ») : que rapporterait-il sur de vraies traces ? (M1.2, M3.2)

Principe : on cherche les derniers tokens écrits plus haut dans le contexte. S'ils y sont, on propose
la suite trouvée comme brouillon, et une seule passe du modèle vérifie tout. Un agent de code recopie
souvent ce qu'il vient de lire, donc le brouillon est souvent juste.

Usage :
    python tools/ngram_lookup.py traces/notif-*/*.jsonl [--match 4 3] [--draft 2 4 8 16]

Une passe produit toujours un token de plus que le brouillon accepté. « Tokens par passe » vaut donc 1
sans spéculatif. Ce n'est **pas** une accélération : une passe plus large lit plus d'experts.

Limites :
- les réponses viennent du modèle de la session enregistrée, pas de Qwen4 ;
- la réflexion n'est pas lisible dans les traces. Elle n'est donc pas comptée, alors qu'elle se copie
  sans doute moins bien ;
- les messages sont réécrits au format de Qwen4 (encoding_qwen4.py:455, révision c93e56b8) : paramètres
  d'outils tels quels, sans échappement. Les balises de rôle sont simplifiées.
"""

from __future__ import annotations

import argparse
import base64
import glob
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import corpus
import trace_replay

CODE_TOOLS = {"Edit", "Write", "MultiEdit", "NotebookEdit"}
KINDS = {"texte": "texte", "code": "code écrit", "commande": "autres outils"}


def render_call(name: str, args: dict) -> str:
    params = "".join(
        f"<parameter={k}>\n{v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)}\n</parameter>\n" for k, v in args.items()
    )
    return f"<tool_call>\n<function={name}>\n{params}</function>\n</tool_call>"


def render_content(content) -> str:
    """Contenu d'un message de l'API Anthropic, en texte."""
    if isinstance(content, str):
        return content
    out = []
    for b in content or []:
        if b["type"] == "text":
            out.append(b["text"])
        elif b["type"] == "tool_use":
            out.append(render_call(b["name"], b["input"]))
        elif b["type"] == "tool_result":
            out.append(render_content(b.get("content")))
    return "\n".join(out)


def render_prompt(body: dict) -> str:
    parts = [render_content(body.get("system")), *(json.dumps(t, ensure_ascii=False) for t in body.get("tools", []))]
    return "\n".join(parts + [render_content(m["content"]) for m in body["messages"]]) + "\n"


def read_answer(rec: dict) -> list[tuple[str, str]]:
    """Réponse enregistrée : [(type de sortie, texte)]. La réflexion est ignorée."""
    raw = b"".join(base64.b64decode(c["b64"]) for c in rec["response"]["chunks"]).decode("utf-8")
    blocks: dict[int, dict] = {}
    for line in raw.splitlines():
        if not line.startswith("data: "):
            continue
        e = json.loads(line[6:])
        if e["type"] == "content_block_start":
            blocks[e["index"]] = {**e["content_block"], "buf": ""}
        elif e["type"] == "content_block_delta":
            blocks[e["index"]]["buf"] += e["delta"].get("text") or e["delta"].get("partial_json") or ""
    out = []
    for _, b in sorted(blocks.items()):
        if b["type"] == "text" and b["buf"]:
            out.append(("texte", b["buf"]))
        elif b["type"] == "tool_use":
            args = json.loads(b["buf"] or "{}")
            out.append(("code" if b["name"] in CODE_TOOLS else "commande", render_call(b["name"], args)))
    return out


def previous_matches(seq: list[int], start: int, n: int) -> list[int]:
    """Pour chaque position i >= start : fin de la dernière copie antérieure des n tokens qui précèdent i, ou -1."""
    last: dict[tuple, int] = {}
    out = []
    for i in range(n, len(seq) + 1):
        key = tuple(seq[i - n : i])
        if i >= start:
            out.append(last.get(key, -1))
        last[key] = i
    return [-1] * (len(seq) + 1 - start - len(out)) + out


@dataclass
class Tally:
    tokens: int = 0
    passes: int = 0
    drafted: int = 0
    accepted: int = 0

    def add(self, other: Tally) -> None:
        for f in ("tokens", "passes", "drafted", "accepted"):
            setattr(self, f, getattr(self, f) + getattr(other, f))


def simulate(seq: list[int], start: int, matches: list[list[int]], draft: int) -> Tally:
    """Écrit seq[start:] passe par passe. `matches` : une liste par longueur de motif, la préférée d'abord."""
    t, i = Tally(tokens=len(seq) - start), start
    while i < len(seq):
        pos = next((m[i - start] for m in matches if m[i - start] >= 0), -1)
        proposal = seq[pos : min(pos + draft, i)] if pos >= 0 else []
        ok = 0
        while ok < len(proposal) and i + ok < len(seq) and proposal[ok] == seq[i + ok]:
            ok += 1
        t.passes += 1
        t.drafted += len(proposal)
        t.accepted += ok
        i += ok + 1  # le modèle fournit lui-même le token qui suit
    return t


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Mesure ce que le spéculatif par n-gram accepterait sur des traces Claude Code.")
    ap.add_argument("traces", nargs="+")
    ap.add_argument("--match", type=int, nargs="+", default=[4, 3], help="longueurs de motif essayées, dans l'ordre")
    ap.add_argument("--draft", type=int, nargs="+", default=[2, 4, 8, 16], help="tokens proposés au plus")
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    encode = corpus.tokenizer(json.loads(corpus.MANIFEST.read_text(encoding="utf-8"))["tokenizer"], corpus.ROOT / "corpus/sources")

    totals = {(d, k): Tally() for d in a.draft for k in KINDS}
    n_answers = 0
    for path in sorted(p for pattern in a.traces for p in glob.glob(pattern)):
        for rec in trace_replay.load(path):
            if rec["method"] != "POST" or rec.get("response", {}).get("status") != 200:
                continue
            seq = encode(render_prompt(json.loads(trace_replay.request_body(rec))))
            n_answers += 1
            for kind, text in read_answer(rec):
                start = len(seq)
                seq = seq + encode(text)
                matches = [previous_matches(seq, start, n) for n in a.match]
                for d in a.draft:
                    totals[d, kind].add(simulate(seq, start, matches, d))
    if not n_answers:
        print("ÉCHEC : aucune réponse à rejouer")
        return 1

    print(f"{n_answers} réponses, motif de {' puis '.join(map(str, a.match))} tokens\n")
    print("| Brouillon max | Sortie | Tokens | Tokens/passe | Acceptés | Proposés pour rien, par passe |\n|---|---|---|---|---|---|")
    for d in a.draft:
        everything = Tally()
        for k in KINDS:
            everything.add(totals[d, k])
        for name, t in [(KINDS[k], totals[d, k]) for k in KINDS] + [("**total**", everything)]:
            if t.tokens:
                rate = f"{t.accepted / t.drafted:.0%}" if t.drafted else "—"
                print(f"| {d} | {name} | {t.tokens} | {t.tokens / t.passes:.2f} | {rate} | {(t.drafted - t.accepted) / t.passes:.2f} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
