# Résultats de bench

Uniquement des chiffres **mesurés sur la machine cible** (RTX 4060 Ti 16 Go, Ryzen 5 5600X, 32 Go DDR4-3600).
Un changement par ligne. Métrique phare : décodage tok/s, batch 1, contexte 32K.

| Date | Commit | Moteur / config | Décodage tok/s @32K | Décodage tok/s @64K | Prefill tok/s | TTFT (trace) | VRAM | KLD vs llama.cpp | Notes |
|------|--------|-----------------|---------------------|---------------------|---------------|--------------|------|------------------|-------|
