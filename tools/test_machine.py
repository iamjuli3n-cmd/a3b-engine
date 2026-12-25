"""Tests du relevé de la machine (issue #16)."""

import machine


def test_scrub_retire_les_donnees_personnelles():
    text = "Size: 16 GB\nSerial Number: 1234ABCD\n\tUUID: GPU-0f\nAsset Tag: x9\n/home/alice/m.gguf alice@tour 00:1a:2B:3c:4d:5e\nmalice"
    assert machine.scrub(text, "alice", "tour") == "Size: 16 GB\n/home/<user>/m.gguf <user>@<machine> <mac>\nmalice"


def test_conditions_de_bench():
    good = {"name": "NVIDIA GeForce RTX 5060 Ti", "display_active": "Disabled"}
    assert machine.warnings(good, [], "Filename Type Size\n", "performance\n") == []
    swaps = "Filename Type Size\n/swap.img file 8G\n"
    bad = machine.warnings({"name": "RTX 4060", "display_active": "Enabled"}, ["Xorg"], swaps, "powersave")
    assert len(bad) == 5
    assert machine.warnings({}, [], None, None) == ["ce n'est pas la machine cible (aucune carte NVIDIA) : résultats à ne pas publier"]
