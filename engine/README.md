# engine/

Cœur C++/CUDA du moteur. Pour l'instant : **ouvrir un GGUF, le vérifier, donner accès aux poids**. Aucun calcul encore.

## Compiler et tester
```bash
cmake -S . -B build -DA3B_CUDA=OFF          # sans CUDA : portable, GitHub
cmake --build build --config Release
python -m pytest engine
```
`cmake` n'est pas dans le PATH du portable : il est fourni avec Visual Studio (`Common7/IDE/CommonExtensions/Microsoft/CMake/CMake/bin`). Sous Windows, seul le compilateur de Microsoft est pris en charge.

```bash
a3b-inspect models/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf      # vérifie et résume
a3b-inspect modele.gguf --tensors                                # un tenseur par ligne
```

## Les fichiers
| Fichier | Rôle |
|---|---|
| `mapped_file` | Projette un fichier en mémoire (mmap), sous Windows et Linux |
| `gguf` | Lit l'en-tête : clés, noms, types, formes, position des poids. Ne connaît rien à Qwen4 |
| `model` | Les dimensions attendues, et les poids rangés par bloc : `model.layers[3].attention->q` |
| `inspect.cpp` | Le programme `a3b-inspect` |
| `error.h` | Une seule sorte d'erreur, avec un message lisible |

## Comment ça marche
**Rien n'est copié.** Le vrai modèle fait 33 Go et la tour a 32 Go de RAM. Avec `mmap`, le fichier apparaît comme un grand tableau en mémoire, mais le système ne lit une page sur le disque que lorsqu'on y touche. Un `Tensor` est donc seulement un type, une forme et un pointeur dans ce tableau.

**Le modèle est en 3 morceaux.** Le premier ne contient que les clés et le tokenizer, les deux autres les poids. On ouvre le premier, les autres suivent.

**Un fichier incompatible est refusé (D-025).** Le moteur ne lit pas les dimensions du modèle pour s'y adapter : il a les siennes, fixées à la compilation (`kReal`), et vérifie que le fichier a exactement les mêmes. Une clé ou un tenseur **inconnu** est aussi un refus. L'ignorer donnerait des sorties fausses sans prévenir.

**Le modèle miniature est le deuxième jeu de dimensions** (`kMini`). C'est ce qui permet de tester sans la tour.

**Aucune taille lue dans le fichier n'est crue sur parole.** Un en-tête abîmé peut annoncer un texte de 10^19 octets : chaque lecture est comparée à ce qui reste dans le fichier.

## Frontière « format de poids » (D-023)
Le reste du moteur ne doit jamais regarder `Tensor::data` lui-même : seuls les kernels de produit matrice-vecteur le feront, un par `Type`. L'interface de ces kernels reste à décider, avec le premier d'entre eux (M2.1).
