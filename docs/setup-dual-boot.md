# Installer Ubuntu 24.04 en dual-boot (un seul SSD)

Cible : la tour (RTX 5060 Ti 16 Go, Ryzen 5600X, un seul NVMe avec Windows 11).
Résultat : au démarrage, un menu propose Ubuntu ou Windows. Windows reste intact.

```
Avant :  [ Windows ......................................... ]
Après :  [ Windows ..................... ][ Ubuntu : 120 Go ]
```

Durée : ~1 h 30, la préparation comprise. Fais-le sans te presser.

## Place nécessaire
Estimation du 2026-12-25, à corriger avec un vrai relevé (`df -h`) une fois la tour installée.

| Contenu | Place | Origine du chiffre |
|---|---|---|
| Poids du modèle (Q4_K_M + MTP) | 34 Go | tailles exactes des fichiers |
| CUDA 13.5 | 8 Go | tailles annoncées par les paquets NVIDIA |
| Ubuntu et outils | ~15 Go | estimation |
| Compilations et profils | ~10 Go | estimation |
| Logits du contrôle de qualité, supprimables ensuite | jusqu'à 24 Go | calcul |
| **Total** | **~90 Go** | |

**Prévoir 120 Go**, pour garder de la marge. Moins de 100 Go serait trop juste, et agrandir la partition plus tard est pénible. Le second format de poids (M6) demanderait de la place en plus.

**La clé USB ne sert qu'à installer** : Ubuntu tourne ensuite depuis un vrai disque. Un SSD externe en USB 3 est possible si le SSD interne est trop plein, mais le modèle se charge plus lentement et la lecture du PLE à chaque token peut fausser les mesures.

---

## Étape 0 — Ce qu'il te faut
- Une clé USB de **8 Go minimum**. Elle sera effacée.
- Un câble Ethernet si possible. Le Wi-Fi marche en général, mais l'Ethernet évite les surprises.
- Un téléphone pour consulter ce guide pendant que le PC redémarre.

## Étape 1 — Préparation sous Windows (indispensable)

### 1.1 Sauvegarder
Copie tes données importantes sur un disque externe ou dans le cloud. Le risque est faible, mais on touche aux partitions.

### 1.2 Récupérer la clé de récupération BitLocker ⚠️ (le piège classique)
Windows 11 chiffre souvent le disque sans prévenir (« chiffrement de l'appareil »). Un changement dans le BIOS peut ensuite déclencher un écran qui demande une clé de 48 chiffres.
1. Va sur https://account.microsoft.com/devices/recoverykey avec ton compte Microsoft.
2. Note la clé sur papier ou sur ton téléphone, pas seulement sur ce PC.
3. Si aucune clé n'apparaît, vérifie dans *Paramètres → Confidentialité et sécurité → Chiffrement de l'appareil* si le chiffrement est actif.

### 1.3 Désactiver le démarrage rapide
*Panneau de configuration → Options d'alimentation → Choisir l'action des boutons d'alimentation → Modifier des paramètres actuellement non disponibles* → décoche **Activer le démarrage rapide**.
Sans ça, Windows laisse son disque « à moitié endormi » et verrouillé.

### 1.4 Libérer 120 Go (réduire la partition Windows)
1. Clic droit sur le menu Démarrer → **Gestion des disques**.
2. Clic droit sur la partition `C:` → **Réduire le volume**.
3. Quantité d'espace à réduire : `122880` Mo (= 120 Go) → **Réduire**.
4. Un bloc **« Non alloué »** apparaît. **Ne le formate pas** : l'installateur d'Ubuntu s'en chargera.

Si Windows propose moins que 120 Go (fichiers non déplaçables), désactive temporairement le fichier d'échange et l'hibernation, ou demande-moi.

### 1.5 Créer la clé USB d'installation
1. Télécharge l'ISO **Ubuntu 24.04 LTS Desktop** sur https://ubuntu.com/download/desktop (~6 Go). Prends la dernière version 24.04.x.
2. Télécharge **Rufus** (https://rufus.ie).
3. Dans Rufus : choisis la clé, puis l'ISO. Schéma de partition **GPT**, système cible **UEFI**. Clique sur **Démarrer** et accepte le mode « image ISO » s'il te le demande.

## Étape 2 — Le BIOS
1. Redémarre. Pendant le logo de la carte mère, appuie sur la touche du **menu de démarrage** : souvent **F8** (ASUS), **F11** (MSI, ASRock) ou **F12** (Gigabyte). La touche s'affiche brièvement à l'écran.
2. Secure Boot, deux possibilités :
   - **Le laisser actif** (recommandé) : il faudra « enrôler une clé MOK » à l'étape 4.
   - **Le désactiver** dans le BIOS. C'est plus simple, mais ça peut déclencher la demande de clé BitLocker au prochain démarrage de Windows, d'où l'étape 1.2.
3. Dans le menu de démarrage, choisis la clé USB, de préférence l'entrée marquée **UEFI**.

## Étape 3 — Installer Ubuntu
1. Menu GRUB de la clé : **Try or Install Ubuntu**. Si l'écran reste noir (ta 5060 Ti est le seul GPU), redémarre et choisis **Ubuntu (safe graphics)**.
2. Langue, clavier (AZERTY français), réseau.
3. Type d'installation : coche **« Installer les logiciels tiers pour le matériel graphique et Wi-Fi »**. Si Secure Boot est actif, l'installateur te demande un **mot de passe** : choisis-en un simple et **retiens-le**, il resservira à l'étape 4.
4. Partitionnement : choisis **« Installer Ubuntu à côté de Windows Boot Manager »**. Ubuntu utilisera l'espace non alloué.
   - ⚠️ Ne choisis **jamais** « Effacer le disque ».
   - Si cette option n'apparaît pas, arrête-toi et demande-moi plutôt que de partitionner à la main.
5. Utilisateur et mot de passe, puis lance l'installation (~15 min). Redémarre et retire la clé.

## Étape 4 — Premier redémarrage
- Si un **écran bleu « Perform MOK management »** apparaît : **Enroll MOK → Continue → Yes**, tape le mot de passe de l'étape 3.3, puis **Reboot**. Il ne revient qu'une fois.
- Le menu **GRUB** propose alors Ubuntu ou Windows Boot Manager. Teste les deux : Windows doit démarrer normalement.

## Étape 5 — Vérifications sous Ubuntu
Ouvre un terminal (Ctrl+Alt+T) :
```bash
sudo apt update && sudo apt full-upgrade -y
nvidia-smi          # doit afficher la RTX 5060 Ti 16 Go, un driver >= 580 (demandé par CUDA 13.x)
lscpu | grep -E "Model name|Flags" | head -2
free -h             # ~31 Go
df -h /             # ~245 Go
```
Si `nvidia-smi` ne répond pas, installe le driver recommandé : `sudo ubuntu-drivers install`, puis redémarre.

> **Blackwell (RTX 50xx)** : NVIDIA n'y supporte que les modules noyau **« open »**. Le paquet doit être un `nvidia-driver-XXX-open` (XXX ≥ 580, demandé par CUDA 13.x). Vérifie avec `ubuntu-drivers devices` avant d'installer ; si c'est la variante propriétaire qui est proposée, installe explicitement la variante `-open`.

## Étape 6 — Ensuite
Suivre `docs/setup-tour.md` : outils, CUDA, llama.cpp, poids du modèle et relevé de la machine, avec un script par étapes. Installer aussi Claude Code sur Ubuntu.

## En cas de pépin
- **Écran BitLocker au démarrage de Windows** : entre la clé de l'étape 1.2.
- **Le PC démarre directement sous Windows, sans menu** : dans le BIOS, mets « ubuntu » en premier dans l'ordre de démarrage UEFI.
- **Écran noir sous Ubuntu** : au menu GRUB, appuie sur `e`, ajoute `nomodeset` à la fin de la ligne `linux`, puis Ctrl+X. Installe ensuite le driver NVIDIA (étape 5).
