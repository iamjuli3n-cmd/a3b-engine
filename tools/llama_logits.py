"""Lecture et écriture des fichiers de log-probabilités de llama.cpp.

C'est le fichier produit par `llama-perplexity --kl-divergence-base f.bin`
(b13186, `tools/perplexity/perplexity.cpp:79-107` et `:459-524`). Notre moteur
écrira le même format, pour que les mêmes outils comparent tout.

Format, petit-boutiste :
    "_logits_", u32 n_ctx, i32 n_vocab, i32 n_chunk, i32 tokens[n_chunk][n_ctx]
puis, pour chaque bloc, n_ctx - 1 - n_ctx/2 positions (la seconde moitié) :
    f32 pas, f32 min, u16 q[n_vocab arrondi au pair]      log p = pas * q + min

⚠️ Le stockage perd de l'information : pas de ~2,4e-4 sur log p, et tout ce qui
est à plus de 16 sous le maximum est ramené à cette limite. Voir noise_floor.py.
"""

from __future__ import annotations

import hashlib
import os
import struct

import numpy as np

MAGIC = b"_logits_"
RANGE = 16.0  # llama.cpp borne les logits à max - 16
Q_MAX = 65535


def _stride(n_vocab: int) -> int:
    """Nombre de u16 par position : 4 pour (pas, min), puis n_vocab arrondi au pair."""
    return 2 * ((n_vocab + 1) // 2) + 4


class LlamaLogits:
    """Un fichier de log-probabilités, lu par morceaux (il pèse ~0,5 Mo par position)."""

    def __init__(self, path: str | os.PathLike):
        self.path = os.fspath(path)
        with open(self.path, "rb") as f:
            head = f.read(20)
            if len(head) < 20 or head[:8] != MAGIC:
                raise ValueError(f"{self.path} : ce n'est pas un fichier de logits de llama.cpp")
            self.n_ctx, self.n_vocab, self.n_chunk = struct.unpack("<Iii", head[8:])
            if self.n_ctx < 4 or self.n_vocab < 1 or self.n_chunk < 1:
                raise ValueError(f"{self.path} : en-tête incohérent")
            raw = f.read(4 * self.n_ctx * self.n_chunk)
        self.first = self.n_ctx // 2
        self.per_chunk = self.n_ctx - 1 - self.first
        self.n_positions = self.n_chunk * self.per_chunk
        offset = 20 + 4 * self.n_ctx * self.n_chunk
        want = offset + 2 * self.n_positions * _stride(self.n_vocab)
        size = os.path.getsize(self.path)
        if size != want:
            raise ValueError(f"{self.path} : {size} octets au lieu de {want} (calcul interrompu ?)")
        self.tokens = np.frombuffer(raw, "<i4").reshape(self.n_chunk, self.n_ctx)
        self._data = np.memmap(self.path, "<u2", "r", offset, (self.n_positions, _stride(self.n_vocab)))

    @property
    def targets(self) -> np.ndarray:
        """Le vrai token suivant de chaque position évaluée, [n_positions]."""
        return self.tokens[:, self.first + 1 :].reshape(-1)

    @property
    def corpus_id(self) -> str:
        """Empreinte du texte évalué et du découpage : deux fichiers comparables ont la même."""
        h = hashlib.sha256(struct.pack("<Iii", self.n_ctx, self.n_vocab, self.n_chunk))
        h.update(self.tokens.tobytes())
        return h.hexdigest()[:16]

    def log_probs(self, start: int, stop: int) -> np.ndarray:
        """log p des positions [start, stop), en float32."""
        rows = np.asarray(self._data[start:stop])
        scale, low = rows[:, :4].copy().view("<f4").T
        return scale[:, None] * rows[:, 4 : 4 + self.n_vocab].astype(np.float32) + low[:, None]


def write_logits(path: str | os.PathLike, tokens: np.ndarray, logits: np.ndarray) -> None:
    """Écrit des logits bruts [n_chunk * per_chunk, n_vocab] dans le format de llama.cpp."""
    tokens = np.asarray(tokens, "<i4")
    logits = np.asarray(logits, np.float32)
    n_chunk, n_ctx = tokens.shape
    n_pos, n_vocab = logits.shape
    if n_pos != n_chunk * (n_ctx - 1 - n_ctx // 2):
        raise ValueError(f"{n_pos} positions pour {n_chunk} blocs de {n_ctx} tokens")
    if not np.all(np.isfinite(logits)):
        raise ValueError("logits non finis (NaN ou inf)")
    with open(path, "wb") as f:
        f.write(MAGIC + struct.pack("<Iii", n_ctx, n_vocab, n_chunk) + tokens.tobytes())
        for x in logits:
            top = float(x.max())
            low = max(float(x.min()), top - RANGE)
            scale = (top - low) / Q_MAX
            log_sum = float(np.log(np.sum(np.exp(x.astype(np.float64) - top))))
            row = np.zeros(_stride(n_vocab), "<u2")
            row[:4] = np.array([scale, low - top - log_sum], "<f4").view("<u2")
            if scale > 0:
                row[4 : 4 + n_vocab] = np.rint((np.maximum(x, low).astype(np.float64) - low) / scale)
            f.write(row.tobytes())
