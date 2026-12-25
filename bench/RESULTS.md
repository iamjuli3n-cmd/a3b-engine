# Résultats de bench

Uniquement des chiffres **mesurés sur la machine cible** (RTX 5060 Ti 16 Go, Ryzen 5 5600X, 32 Go DDR4-3600).
Un changement par ligne. Métrique phare : décodage tok/s, batch 1, contexte 32K.

**Protocole** (`bench/bench_server.py`, #15) : 5 runs après un run de chauffe, médiane par texte. La dispersion est (max − min) / médiane, avec une tolérance de 3 % (valeurs proposées, à confirmer à la première mesure sur la tour). Le script affiche la ligne à copier ici ; les résultats complets vont dans `bench/raw/`.

| Date | Commit | Moteur / config | Décodage tok/s @32K | Décodage tok/s @64K | Prefill tok/s | TTFT (trace) | VRAM | KLD vs llama.cpp | Notes |
|------|--------|-----------------|---------------------|---------------------|---------------|--------------|------|------------------|-------|
