"""Référence Python de Qwen4-35B-A3B, écrite à la main (phase 1.5).

But : la version la plus simple et la plus lisible possible, pas la plus rapide. Elle sert ensuite de
corrigé aux kernels CUDA.

Énoncé et conseils : reference/README.md. Formules : docs/qwen4-35b-a3b-reference.md.
Vérifier où tu en es : python reference/verifier.py

Conventions
    T            nombre de tokens traités d'un coup, toujours la première dimension
    W            dictionnaire des poids : nom GGUF -> tableau float32, forme [sorties, entrées]
    p            préfixe des noms, par exemple "blk.0." ou "blk.0.hc_attn_"
    hp           hyperparamètres, sans le préfixe « qwen4exp. », par exemple hp["ssm.state_size"]
    note(s, v)   signale une valeur intermédiaire au vérificateur, avec son symbole dans la fiche.
                 Facultatif, mais c'est ce qui permet de trouver la première étape fausse.
"""

import numpy as np


def ignore(symbole, valeur):
    """`note` par défaut : ne fait rien."""


# Étape 1
def load_gguf(path):
    """Lit un GGUF. Renvoie (hp, W)."""
    raise NotImplementedError


# Étape 2
def rms_norm(x):
    """RMSNorm sur la dernière dimension, sans le gain. Même forme que x."""
    raise NotImplementedError


# Étape 3
def hc_mix(R, W, p, note=ignore):
    """Mélange les 4 flux. R [T, 4, d] -> x [T, d], w [T, 4]. À noter : "n", "G"."""
    raise NotImplementedError


# Étape 4
def hc_combine(R, y, w):
    """Ajoute la sortie du bloc aux 4 flux. R [T, 4, d], y [T, d], w [T, 4] -> [T, 4, d]."""
    raise NotImplementedError


# Étape 5
def deltanet(x, W, p, hp, note=ignore):
    """Gated DeltaNet, état nul au départ. x [T, d] -> y [T, d].

    À noter : "qkv_z", "u", "q", "k", "v", "beta", "g", "S" (après le dernier token), "o".
    """
    raise NotImplementedError


# Étape 6
def moe(x, W, p, hp, note=ignore):
    """MoE. x [T, d] -> y [T, d]. À noter : "p", "E", "routes", "partage"."""
    raise NotImplementedError


# Étape 7
def layer(R, W, i, hp):
    """Une couche entière avec DeltaNet. R [T, 4, d] -> R [T, 4, d]."""
    raise NotImplementedError
