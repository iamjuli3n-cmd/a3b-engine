# a3b-engine

Moteur d'inférence local écrit from scratch (C++20 + CUDA), dédié à **un seul modèle** : Qwen4-35B-A3B.
Objectif : maximiser les tokens/seconde en décodage (batch 1, mono-utilisateur) sur une RTX 5060 Ti 16 Go
+ Ryzen 5 5600X, **sans changer les sorties du modèle** par rapport à llama.cpp sur les mêmes poids.

> Projet personnel et indépendant. Qwen4-35B-A3B est le modèle supporté ; ce projet n'est ni affilié
> à l'équipe Qwen ni approuvé par elle.

## État

**Phase 0 : baseline et outillage.** Rien n'est encore fonctionnel. Aucun chiffre de performance publié
pour l'instant : les résultats mesurés iront dans [`bench/RESULTS.md`](bench/RESULTS.md).

## Principes

- **Qualité** : à poids identiques (GGUF Q4_K_M), les sorties doivent correspondre à celles de llama.cpp.
  Avec les mêmes experts choisis : top-1 identique sur ≥ 99,5 % des positions et KL moyenne < 1e-4.
  En choix libre : pas plus d'écart que llama.cpp n'en a avec lui-même, à 20 % près.
- **Mesurer avant d'optimiser** : chaque optimisation est justifiée par un profil et benchée seule.
- **Apprendre** : chaque feature s'accompagne d'un cours en français dans [`docs/cours/`](docs/cours/).

## Arborescence

```
engine/      cœur C++/CUDA (loader, graphe de décodage)
kernels/     kernels CUDA + CPU (AVX2) avec leurs tests
reference/   implémentation de référence Python (oracle)
tools/       scripts : comparaison de logits, stats de routage, KLD, corpus
bench/       scripts de bench + RESULTS.md
docs/        référence modèle, DECISIONS.md, PROFILING.md, cours/
third_party/ dépendances externes (llama.cpp en sous-module, comme référence et baseline)
```

## Crédits

[ggml / llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT) sert de référence de qualité et de baseline.
Tout kernel repris ou adapté de llama.cpp le mentionne dans son en-tête.

Les poids du modèle ne sont pas distribués dans ce dépôt.

## Licence

MIT, voir [LICENSE](LICENSE).
