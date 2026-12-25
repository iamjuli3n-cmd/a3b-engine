# Profilage et estimation des leviers (phase 1)

Ce document rassemble les mesures qui décident de l'ordre des leviers en phase 3. Les profils sur la tour (M1.1) et le routage des experts (M1.2) viendront s'y ajouter.

## Copie n-gram dans les sessions Claude Code (M1.2, #18)
**Question** : quand Claude Code écrit, quelle part recopie du texte déjà présent dans le contexte ? Le spéculatif par n-gram (M3.2) propose cette suite comme brouillon, et le modèle la vérifie en une seule passe.

**Méthode** : `tools/ngram_lookup.py` rejoue 33 réponses de 3 sessions du 2026-12-25 (traces de #8, `notif` v0.1.0), en tokens Qwen4. Motif de 4 tokens, sinon de 3. Un token par passe = pas de spéculatif.

| Sortie | Tokens | Brouillon de 2 | de 4 | de 8 | de 16 |
|---|---|---|---|---|---|
| Texte | 1 603 | 1,12 | 1,14 | 1,15 | 1,15 |
| Code écrit (`Edit`, `Write`) | 4 569 | 2,59 | **3,83** | 5,84 | 8,06 |
| Autres outils (`Bash`, `Read`…) | 5 499 | 1,81 | 2,14 | 2,46 | 2,68 |
| **Total** | 11 671 | 1,87 | **2,26** | 2,65 | 2,91 |
| *Tokens proposés pour rien, par passe* | | *0,25* | *0,63* | *1,39* | *3,07* |

Par session, avec un brouillon de 4 : 2,21 (ajout d'une option), 1,78 (correction), 2,48 (refactorisation). Sur le code seul : 3,76, 3,21 et 3,95.

**Ce qu'on en tire**
- Le code écrit se copie très bien, le texte presque pas. Le n-gram et le MTP devraient donc se compléter : à vérifier en M3.2.
- Au-delà de 8 tokens, le total gagne peu et le travail perdu double. La longueur du brouillon devrait dépendre de la situation, par exemple s'allonger quand les brouillons précédents ont été acceptés.

**Limites**
- **Ce ne sont pas des accélérations.** Une passe plus large lit plus d'experts : son coût se mesurera sur la tour, avec `tools/moe_cache_sim.py --tokens`.
- Les réponses viennent de Sonnet, pas de Qwen4. À refaire avec les sessions de M1.2.
- La réflexion du modèle n'est pas lisible dans les traces, donc pas comptée. Elle se copie sans doute moins bien (non mesuré) : avec la réflexion activée, le total réel devrait être plus bas.
- Trois petits tickets sur un seul projet Rust.
