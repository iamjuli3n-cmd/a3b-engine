"""Tests de la mesure du spéculatif par n-gram (issue #18)."""

import base64
import json
import random

import ngram_lookup as ng


def naive(seq, start, ns, draft):
    """Même règle, en relisant tout le contexte à chaque passe."""
    i, passes, drafted, accepted = start, 0, 0, 0
    while i < len(seq):
        proposal = []
        for n in ns:
            ends = [e for e in range(n, i) if i >= n and seq[e - n : e] == seq[i - n : i]]
            if ends:
                proposal = seq[ends[-1] : i][:draft]
                break
        ok = 0
        for x, y in zip(proposal, seq[i:]):
            if x != y:
                break
            ok += 1
        passes, drafted, accepted, i = passes + 1, drafted + len(proposal), accepted + ok, i + ok + 1
    return passes, drafted, accepted


def test_egal_a_l_oracle_naif():
    rng = random.Random(1)
    for _ in range(200):
        seq = [rng.randrange(4) for _ in range(rng.randrange(5, 60))]
        start, ns, draft = rng.randrange(0, len(seq)), rng.choice([[3], [4, 2], [2, 1]]), rng.randrange(1, 9)
        t = ng.simulate(seq, start, [ng.previous_matches(seq, start, n) for n in ns], draft)
        assert (t.passes, t.drafted, t.accepted) == naive(seq, start, ns, draft)


def test_exemple_a_la_main():
    # contexte 1 2 3 4 5 6, puis on écrit 1 2 3 4 5 9 : motif de 2, brouillon de 8
    seq = [1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 9]
    t = ng.simulate(seq, 6, [ng.previous_matches(seq, 6, 2)], 8)
    # passes : 1 | 2 | brouillon 3 4 5 6 1 2, trois acceptés, puis 9
    assert (t.tokens, t.passes, t.drafted, t.accepted) == (6, 3, 6, 3)


def test_sans_repetition_une_passe_par_token():
    seq = list(range(50))
    t = ng.simulate(seq, 20, [ng.previous_matches(seq, 20, 3)], 8)
    assert (t.tokens, t.passes, t.drafted) == (30, 30, 0)


def test_rendu_des_messages_et_de_la_reponse():
    events = [
        {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "x"}},
        {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "Voilà"}},
        {"type": "content_block_start", "index": 2, "content_block": {"type": "tool_use", "name": "Edit", "input": {}}},
        {"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": '{"new_string": "a\\n'}},
        {"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": '\\"b\\"", "all": true}'}},
    ]
    raw = "".join(f"event: x\ndata: {json.dumps(e, ensure_ascii=False)}\n\n" for e in events).encode()
    cut = raw.index("à".encode()) + 1  # un morceau peut couper un caractère en deux
    rec = {"response": {"chunks": [{"b64": base64.b64encode(p).decode()} for p in (raw[:cut], raw[cut:])]}}
    call = '<tool_call>\n<function=Edit>\n<parameter=new_string>\na\n"b"\n</parameter>\n<parameter=all>\ntrue\n</parameter>\n</function>\n</tool_call>'
    assert ng.read_answer(rec) == [("texte", "Voilà"), ("code", call)]
    body = {
        "system": [{"type": "text", "text": "S"}],
        "messages": [{"role": "user", "content": "U"}, {"role": "user", "content": [{"type": "tool_result", "content": [{"type": "text", "text": "R"}]}]}],
    }
    assert ng.render_prompt(body) == "S\nU\nR\n"
