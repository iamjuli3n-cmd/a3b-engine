# Cours 01 : l'architecture de Qwen4-35B-A3B

Ce cours explique **l'idée et le pourquoi** de chaque bloc du modèle. Les formules exactes, les noms de tenseurs et les sources sont dans la [fiche de référence](../qwen4-35b-a3b-reference.md), citée ici « fiche ».

| Section | État |
|---|---|
| [1. Hyper-connections](#1-hyper-connections) | acquise |
| [2. Gated DeltaNet](#2-gated-deltanet) | écrite |
| 3. QSA et son indexer | à venir |
| 4. MoE | à venir |
| 5. PLE | à venir |
| 6. MTP | à venir |

Chaque section se termine par une case « je sais l'expliquer ». C'est toi qui la coches.

## Le trajet d'un token
```
token → embedding → [ couche 0 ] → [ couche 1 ] → … → [ couche 39 ] → mélange final → LM head → token suivant

une couche :   mélange → DeltaNet ou QSA → ajout   puis   mélange → MoE → ajout
```
- **DeltaNet ou QSA** : le token va chercher de l'information dans le passé. Trois couches sur quatre utilisent le DeltaNet, la quatrième la QSA.
- **MoE** : le token est transformé seul, sans regarder les autres.
- **Mélange et ajout** : ce sont les hyper-connections. Elles relient tous les blocs entre eux, donc on commence par elles.

Détail : fiche, [Enchaînement d'une couche](../qwen4-35b-a3b-reference.md#enchaînement-dune-couche).

---

## 1. Hyper-connections

### Le point de départ : le résidu classique
Dans un transformer habituel, chaque token porte un vecteur, le **résidu**. Chaque bloc le lit, calcule quelque chose, puis **ajoute** son résultat :
```
R = R + bloc(norme(R))
```
C'est comme un carnet unique que tous les blocs se passent : chacun lit tout et écrit à la suite. L'ajout compte beaucoup, car rien n'est effacé et l'information du début peut traverser 40 couches.

La limite : il n'y a qu'un carnet. Un bloc ne peut pas dire « cette note est utile pour la suite, celle-là beaucoup moins ».

### L'idée : quatre carnets au lieu d'un
Ici, chaque token porte **4 résidus**, appelés **flux**, de 2 048 valeurs chacun. Au départ, ce sont 4 copies de l'embedding. Autour de chaque bloc, il y a deux opérations :

1. **Mélanger (lire)** : fabriquer une seule entrée de 2 048 valeurs à partir des 4 flux. Une **porte** entre 0 et 1, pour chaque valeur de chaque flux, dit combien on en prend.
2. **Ajouter (écrire)** : le bloc produit une seule sortie `y`. On l'ajoute aux 4 flux, avec un **poids différent par flux**, entre 0 et 2.

```
        flux 0 ─┐                              ┌─► flux 0 + w0 · y
        flux 1 ─┤  portes                      ├─► flux 1 + w1 · y
R =     flux 2 ─┼────────► x ──► bloc ──► y ───┼─► flux 2 + w2 · y
        flux 3 ─┘                              └─► flux 3 + w3 · y
```
Les portes et les poids `w` ne sont pas fixes : ils sont **recalculés pour chaque token**, à partir de son résidu. Le modèle décide donc au cas par cas quoi lire et où écrire.

**Ce que ça implique** : un ajout ne mélange jamais les flux entre eux. Tous reçoivent les mêmes `y`, avec des dosages différents. Chaque flux est donc une **pondération différente du même historique** : l'un peut garder surtout le début, un autre surtout les dernières couches. Seul le PLE, à la couche 1, ajoute aussi une partie propre à chaque flux.

Pourquoi les auteurs de cette famille de méthodes le font : pour ajuster la force des liens entre couches éloignées et obtenir un meilleur modèle au pré-entraînement ([article d'origine](https://arxiv.org/abs/2409.19606), résumé). Nous n'avons pas comparé la variante de Qwen à celle de l'article.

### Un exemple à la main
Deux flux de 2 valeurs, avec des portes choisies pour l'exemple. Le flux 1 est 10 fois plus petit que le flux 0.

| Étape | Flux 0 | Flux 1 |
|---|---|---|
| Résidu `R` | [3 ; 4] | [0,3 ; −0,4] |
| Taille moyenne (RMS) | 3,54 | 0,354 |
| Normalisé `N` | [0,85 ; 1,13] | [0,85 ; −1,13] |
| Portes `G` | [0,9 ; 0,5] | [0,1 ; 0,5] |

- **Lire** : `x` = moyenne de `G × N` = [(0,9 × 0,85 + 0,1 × 0,85) / 2 ; (0,5 × 1,13 − 0,5 × 1,13) / 2] = **[0,42 ; 0]**.
- **Le bloc répond**, disons, `y` = [1 ; −2].
- **Écrire** avec `w` = [1 ; 0,2] : flux 0 = **[4 ; 2]**, flux 1 = **[0,5 ; −0,8]**.

Une fois normalisés, les deux flux ont la même taille : le petit compte autant que le grand, et ce sont les portes qui décident. C'est pour cela que la norme se fait **flux par flux**. Avec une norme commune, le flux 1 serait resté 10 fois plus petit et presque invisible.

L'écriture se fait dans le résidu **d'origine**, pas dans la version normalisée. La norme ne sert qu'à lire.

**Et si on oubliait la norme ?** Avec les mêmes portes, on lirait `x` = [1,37 ; 0,90]. Le flux 0 seul donnerait [1,35 ; 1,00] : le flux 1 ne compte presque plus. Le dégât est **à la lecture**. À l'écriture, il y aurait toujours 4 flux, chacun avec son poids.

| | Lire (avant le bloc) | Écrire (après le bloc) |
|---|---|---|
| Ce qui se passe | 4 flux → une entrée `x` | une sortie `y` → 4 flux |
| Ce qui dose | les portes `G`, entre 0 et 1 | les poids `w`, entre 0 et 2 |
| Flux utilisés | normalisés | d'origine |
| Les flux changent ? | non | oui, et c'est là qu'ils se séparent |

### Le calcul des portes, et l'astuce du rang faible
Il faut 8 192 portes (4 × 2 048), calculées à partir de 8 192 valeurs. Une matrice directe aurait 67 millions de paramètres, et il en faudrait 81. Le modèle passe donc par un goulot de 256 valeurs :
```
8 192 valeurs ──► 256 ──► 8 192 portes        soit 4,2 millions de paramètres, 16 fois moins
```
C'est le **rang faible** : on suppose que 256 nombres suffisent à résumer « que faut-il lire ? ». Les 4 poids `w` sont calculés à partir des mêmes valeurs normalisées.

### Ce que ça coûte
- **81 mélanges par token** : 2 par couche, plus un avant la LM head.
- **0,53 Go lus par token**, sur 3,27 Go au total, soit **16 %** (calcul). C'est presque autant que la LM head (0,54 Go) ou que les experts routés (0,57 Go). Ces matrices doivent donc rester en VRAM.
- **Aucune mémoire d'un token à l'autre** : contrairement au DeltaNet ou à la QSA, il n'y a rien à garder ni à annuler si le spéculatif se trompe.

### Pour notre moteur
- Le GGUF range la matrice qui descend vers 256 et celle qui donne les 4 poids `w` **dans un seul tenseur** de 260 lignes. Un seul produit matrice-vecteur donne donc les deux.
- Il n'y a **aucune autre norme** autour des blocs : celle du mélange remplace la norme d'entrée habituelle.
- llama.cpp a déjà un kernel CUDA qui fusionne ces étapes (`ggml/src/ggml-cuda/dsv4-hc.cu`). C'est un candidat pour M3.3.

**Les trois pièges à l'implémentation**
1. Norme par flux (sur 2 048), pas sur 8 192.
2. La division par 4 se fait **avant** le SiLU, pas après.
3. Le gain de la norme est déjà stocké sous la forme `1 + w` dans le GGUF : ne pas rajouter 1.

Détail : fiche, [Hyper-connections](../qwen4-35b-a3b-reference.md#hyper-connections).

### Vérifie que tu sais l'expliquer
Essaie de répondre avant d'ouvrir les réponses.

1. Au départ, les 4 flux sont identiques. Qu'est-ce qui les rend différents ensuite ?
2. Pourquoi normaliser chaque flux séparément ?
3. Que se passe-t-il si les 4 poids `w` valent tous 1 ?

<details>
<summary>Réponses</summary>

1. Les poids `w`, différents pour chaque flux. Tous reçoivent la même sortie `y`, mais pas à la même dose. À la couche 1, le PLE ajoute aussi une partie propre à chaque flux.
2. Pour qu'un flux de petite taille reste lisible. Sans cela, le plus grand écraserait les autres, et les portes ne pourraient pas vraiment choisir.
3. Chaque flux reçoit `y` tel quel, comme dans un résidu classique. C'est ce qui arrive quand la matrice qui calcule `w` donne 0, car `2 · sigmoid(0) = 1`.

</details>

- [x] **Je sais l'expliquer**

---

## 2. Gated DeltaNet

### Le point de départ : l'attention garde tout
Pour regarder le passé, l'attention classique donne à chaque token trois vecteurs :
- une **clé** (`k`) : l'étiquette de ce qu'il contient ;
- une **valeur** (`v`) : le contenu ;
- une **requête** (`q`) : ce que le token cherche.

Elle garde les clés et les valeurs de **tous** les tokens passés, et compare chaque requête à toutes les clés. C'est comme des archives : rien ne se perd, mais elles grossissent à chaque token et il faut tout relire à chaque fois.

### L'idée : un tableau blanc de taille fixe
Le DeltaNet remplace les archives par un **tableau blanc**, l'état `S`. Sa taille ne change jamais, que le contexte fasse 100 ou 100 000 tokens. Chaque token y fait deux choses :
- **écrire** sa valeur à l'endroit désigné par sa clé ;
- **lire** ce qui se trouve à l'endroit désigné par sa requête.

Le prix à payer : un tableau blanc finit par se remplir. Les anciennes notes sont corrigées, atténuées ou recouvertes. Le DeltaNet garde donc un **résumé** du passé, pas une copie. C'est pour cela qu'une couche sur quatre est une QSA, qui peut retrouver un token précis (section 3).

### Le « delta » : corriger au lieu d'empiler
Que faire si l'endroit est déjà occupé ? La méthode simple ajoute la nouvelle valeur à l'ancienne, et les deux se mélangent. Le DeltaNet lit d'abord ce qui est écrit, puis n'ajoute que **la différence**. C'est ce que veut dire « delta ».
```
lu = ce que S contient pour cette clé
δ  = nouvelle valeur − lu
S  = S + δ, à l'endroit de la clé
```

### Le « gated » : trois réglages par token
Le modèle calcule ces réglages pour chaque token et chaque tête :

| Réglage | Question | Effet |
|---|---|---|
| Oubli (`e^g`, entre 0 et 1) | Faut-il effacer un peu tout le tableau ? | multiplie tout l'état avant l'écriture |
| Écriture (`β`, entre 0 et 1) | Cette note mérite-t-elle d'être écrite ? | dose la correction `δ` |
| Sortie (`z`, une valeur par composante) | Ce que je viens de lire est-il utile ? | filtre le résultat de la lecture |

Les deux premiers se complètent : l'oubli efface vite et partout, le delta corrige à un endroit précis ([Gated Delta Networks](https://arxiv.org/abs/2412.06464), résumé).

### Un exemple à la main
Un tableau à deux places. Le modèle lit du code : `x = 5`, puis `y = 1`, puis `x = 8`.

| Étape | Lu à cette place | δ | État [x ; y] |
|---|---|---|---|
| Départ | | | [0 ; 0] |
| Écrire `x = 5` | 0 | 5 | [5 ; 0] |
| Écrire `y = 1` | 0 | 1 | [5 ; 1] |
| Écrire `x = 8` | 5 | **3** | **[8 ; 1]** |

- **Sans le delta**, on ajouterait 8 à 5. On lirait `x` = 13, ce qui n'a aucun sens.
- **Avec `β` = 0,5**, on n'écrit que la moitié de la correction : [6,5 ; 1].
- **Avec un oubli de 0,5** au token suivant, tout est divisé par deux : [4 ; 0,5]. L'oubli touche aussi `y`, qui n'avait rien demandé.

Dans le vrai modèle, une clé n'est pas un numéro de place. C'est une **direction** dans un espace à 128 dimensions. Deux clés qui se ressemblent se partagent donc un peu la même place, et écrire l'une modifie l'autre. Les clés sont ramenées à une longueur de 1 : sans cela, relire une valeur juste après l'avoir écrite ne rendrait pas la bonne.

### Le bloc complet, dans l'ordre
1. À partir de l'entrée `x`, calculer `q`, `k`, `v` et les trois réglages.
2. Faire passer `q`, `k` et `v` par une **petite convolution** : elle les mélange avec ceux des 3 tokens précédents, pour capter le contexte tout proche. Les réglages n'y passent pas.
3. **Oublier**, puis **corriger**, puis **lire**. La lecture vient après l'écriture : le token voit donc sa propre note.
4. Normaliser, filtrer par la porte de sortie, et revenir à 2 048 valeurs.

Tout cela se fait dans **32 tableaux en parallèle** (les têtes), de 128 × 128 chacun. Les têtes vont par deux : deux tableaux partagent la même clé et la même requête, mais ont chacun leur valeur, leur oubli et leur écriture.

### Ce que ça coûte
- **Poids** : 1,08 Go lus par token, soit **33 %** des 3,27 Go (calcul). C'est la plus grosse part, devant les experts routés (0,57 Go).
- **État** : 63 Mo pour les 30 couches, quelle que soit la longueur du contexte. Si ces couches gardaient un cache comme les couches QSA, il faudrait 4 Go à 64K (calcul).
- **Trafic** : l'état est lu **et** réécrit à chaque token, soit ~126 Mo de plus. Les archives de l'attention, elles, ne sont jamais réécrites.

### Pour notre moteur
- **Le retour arrière est difficile.** Quand le spéculatif propose des tokens qui sont ensuite rejetés, l'attention n'a qu'à oublier les dernières lignes. Ici, l'ancien contenu a été modifié sur place. Il faut donc garder une copie de l'état (63 Mo) ou de quoi le recalculer. Le choix se fera en M3.2.
- **Les tokens dépendent les uns des autres.** Pour corriger, le token 2 doit lire l'état laissé par le token 1. Dans une passe de plusieurs tokens, cette partie se fait dans l'ordre. C'est aussi ce qui permet d'obtenir le même résultat au bit près pour 1 ou k tokens (D-030).
- Cette boucle (« scan ») est un bon candidat pour **un kernel CUDA que tu écriras** : elle est courte, et elle contient toute l'idée du bloc.

**Les pièges à l'implémentation**
1. L'ordre compte : oublier, puis mesurer l'écart sur l'état **déjà atténué**, puis écrire, puis lire.
2. La clé et la requête sont divisées par la racine de la **somme** des carrés. La norme de sortie, elle, utilise la **moyenne**.
3. Dans le GGUF, la tête V `j` va avec la tête K `j mod 16`. Dans le code Hugging Face, c'est `j // 2`. Comparer les deux sans réordonner donne des écarts énormes.
4. La convolution garde en mémoire ses **entrées** (avant le SiLU), pas ses sorties.
5. Le gain de la norme de sortie s'utilise tel quel, sans `1 + w`.

Détail : fiche, [Gated DeltaNet](../qwen4-35b-a3b-reference.md#gated-deltanet-30-couches).

### Vérifie que tu sais l'expliquer
1. Pourquoi la mémoire du DeltaNet ne grossit-elle pas avec le contexte, et qu'est-ce qu'on y perd ?
2. L'état contient `x = 8`. Un token écrit `x = 10` avec `β` = 0,5. Que vaut `δ` avant d'être dosé, et que lit-on ensuite pour `x` ?
3. Le spéculatif propose 2 tokens, et les 2 sont rejetés. Pourquoi est-ce plus gênant pour le DeltaNet que pour l'attention ?

<details>
<summary>Réponses</summary>

1. Il écrit dans un état de taille fixe au lieu de garder chaque token. On y perd le détail : les anciennes notes sont corrigées, atténuées ou recouvertes par les nouvelles.
2. L'écart est 10 − 8 = 2. On en écrit la moitié, donc on lit 8 + 1 = 9.
3. L'attention supprime les deux dernières lignes de son cache, et le reste est intact. Le DeltaNet a modifié son état sur place : il faut une copie d'avant, ou le recalculer.

</details>

- [ ] **Je sais l'expliquer**
