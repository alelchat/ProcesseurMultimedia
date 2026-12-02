# Processeur multimédia

Ce projet réalise un étalement linéaire du contraste d'images au format PGM
ASCII `P2`, avec des pixels compris entre 0 et 255 (`maxval = 255`).
Les formats PGM binaire `P5`, PNG et JPEG ne sont pas pris en charge.

## Contenu du projet

- `sources/Constraste.c` : programme C scalaire de référence.
- `sources/Constraste_OpenMP.c` : variante OpenMP parallélisée.
- `sources/Constraste_CUDA.cu` : variante CUDA, avec réduction min/max sur GPU.
- `sources/Constraste_AVX_int.c` : variante AVX2 avec des `int`.
- `sources/Constraste_AVX_float.c` : variante AVX2 avec des `float`.
- `sources/Constraste_AVX_short.c` : variante AVX2 avec des `short`.
- `sources/Constraste_AVX_char.c` : variante AVX2 avec des `char`.
- `sources/pgm_typed.h` : lecture et écriture communes aux variantes typées.
- `bin/` : exécutables compilés.
- `benchmark_contraste.py` : script Python qui exécute les variantes de
  Constraste plusieurs fois et génère un graphique comparatif des temps
  moyens, avec les informations de la machine.
- `images/` : images PGM d'entrée.
- `results/images/` : images traitées par les programmes C.
- `results/graph/` : graphiques générés par le benchmark.
- `requirements.txt` : dépendances Python nécessaires au benchmark.

## Prérequis

- Python 3.9 ou plus récent ;
- GCC ;
- le toolkit CUDA (`nvcc`) et une carte graphique compatible CUDA pour la
  variante CUDA ;
- `pip` ;
- une image PGM au format ASCII `P2`, avec `maxval` égal à `255`.

## Installation des dépendances Python

Depuis le dossier du projet :

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

Le module `matplotlib` est la seule dépendance externe. Les autres modules
utilisés par le script Python appartiennent à la bibliothèque standard.

## Compilation du programme C

Le programme utilise `clock_gettime`, qui nécessite l'activation de l'API
POSIX lors de la compilation :

```bash
gcc -Wall -Wextra -std=c11 -D_POSIX_C_SOURCE=199309L \
  sources/Constraste.c -o bin/Constraste -lm
```

Pour compiler la variante AVX2, qui conserve le programme scalaire intact :

```bash
gcc -Wall -Wextra -O3 -mavx2 -std=c11 \
  -D_POSIX_C_SOURCE=199309L sources/Constraste_AVX_int.c \
  -o bin/Constraste_AVX_int -lm
```

Cette variante nécessite un processeur compatible AVX2. Elle produit le même
nom de fichier de sortie que la version classique ; il faut donc comparer ou
renommer les résultats entre deux exécutions si nécessaire.

  La variante `float` utilise également des instructions AVX2 pour réduire
  efficacement les minimums et maximums, en plus de ses opérations flottantes
  vectorielles AVX. Compilez-la avec les mêmes options :

  ```bash
  gcc -Wall -Wextra -O3 -mavx2 -std=c11 \
    -D_POSIX_C_SOURCE=199309L sources/Constraste_AVX_float.c \
    -o bin/Constraste_AVX_float -lm
  ```

Pour compiler la variante OpenMP :

```bash
gcc -Wall -Wextra -O3 -fopenmp -std=c11 \
  sources/Constraste_OpenMP.c -o bin/Constraste_OpenMP -lm
```

## Exécution du programme C

Le programme prend le chemin d'une image PGM en argument :

```bash
./bin/Constraste images/image1.pgm
```

L'en-tête doit contenir `P2`, les dimensions de l'image et `255`, suivis des
valeurs ASCII des pixels. Les commentaires PGM commençant par `#` sont
acceptés dans l'en-tête. Le script Python vérifie ce format avant de lancer
les exécutables et arrête le benchmark avec un message explicite si le fichier
est dans un autre format.

Le résultat est écrit dans `results/images/` sous le nom `<image>_new.pgm`.
Par exemple, `images/image1.pgm` produit
`results/images/image1.pgm_new.pgm`.

La variante OpenMP s'exécute avec la même syntaxe :

```bash
./bin/Constraste_OpenMP images/image1.pgm
```

Elle produit `results/images/image1.pgm_OpenMP_new.pgm`. Le nombre de threads
peut être contrôlé avec la variable d'environnement `OMP_NUM_THREADS`.

## Variante CUDA

Depuis la racine du projet, compiler sur une machine disposant du toolkit CUDA :

```bash
nvcc -O3 -std=c++14 sources/Constraste_CUDA.cu -o bin/Constraste_CUDA
```

Le programme lit une image PGM P2 et écrit
`results/images/<nom_image>_CUDA_new.pgm`. Le kernel CUDA calcule le minimum
et le maximum globaux par réduction par bloc, puis un second kernel applique
l'étalement linéaire. Pour une image constante, les pixels de sortie sont mis
à zéro, comme dans la version de référence.

Le benchmark CUDA est séparé du benchmark des variantes CPU :

```bash
python3 benchmark_contraste.py images/image1.pgm --cuda
```

Il génère `results/graph/image1_cuda.png`, qui contient uniquement deux barres :
le temps du coeur CUDA (les deux kernels, mesurés par événements CUDA) et le
temps global GPU (allocations mémoire GPU, transferts hôte↔GPU et calcul).
La lecture et l'écriture du fichier PGM ainsi que la préparation du benchmark
ne sont pas incluses dans le temps global. Le nombre d'exécutions se règle avec
`--iterations`, comme pour les autres mesures.

Le programme affiche également le temps de calcul de l'étalement du contraste
en secondes, millisecondes et microsecondes.

La variante AVX2 s'exécute de la même manière :

```bash
./bin/Constraste_AVX_int images/image1.pgm
```

Les variantes `float`, `short` et `char` se compilent de la même manière en
remplaçant le nom du fichier source. Chaque variante stocke réellement ses
pixels dans le type annoncé (`float`, `int32_t`, `int16_t` ou `uint8_t`).
Un registre AVX2 de 256 bits contient respectivement 8 `float`, 8 `int32_t`,
16 `int16_t` ou 32 `uint8_t`. En pratique, les variantes `float`, `int` et
`short` traitent respectivement 8, 8 et 16 pixels par itération vectorielle.
La variante `char` traite 8 pixels dans chaque registre AVX2. Elle utilise
quatre registres par itération pour traiter 32 pixels au total. La boucle
vectorisée ne démarre que lorsqu'au moins 32 pixels restent disponibles ;
les pixels restants sont traités scalairement sans lecture au-delà du tableau.
Leurs sorties sont
nommées avec le type utilisé, par exemple
`results/image1.pgm_AVX_char_new.pgm`.

## Exécution du benchmark

Après compilation du programme C et installation des dépendances :

```bash
python3 benchmark_contraste.py images/image1.pgm
```

Par défaut, le benchmark exécute 100 fois chacune des six variantes présentes
dans `bin/` (`Constraste`, `Constraste_OpenMP`, `Constraste_AVX_int`,
`Constraste_AVX_float`, `Constraste_AVX_short` et `Constraste_AVX_char`). Il affiche le temps de
chaque itération, calcule le temps moyen de chaque variante, puis crée :

```text
results/graph/image1_comparison.png
```

Le graphique contient :

- une barre par variante ;
- le temps moyen de calcul en millisecondes ;
- toutes les caractéristiques de la machine dans un encadré : système
  d'exploitation, noyau, architecture, processeur, fréquence, cœurs, RAM,
  disponibilité d'AVX2, version de Python et date du benchmark.

### Options du benchmark

Modifier le nombre d'itérations :

```bash
python3 benchmark_contraste.py images/image1.pgm --iterations 250
```

Mesurer seulement certains exécutables :

```bash
python3 benchmark_contraste.py images/image1.pgm \
  --executable ./bin/Constraste \
  --executable ./bin/Constraste_AVX_int
```

Lorsque seul OpenMP est sélectionné, le benchmark teste automatiquement le
programme avec 1 thread, puis avec chaque nombre de threads jusqu'au nombre de
processeurs logiques disponibles :

```bash
python3 benchmark_contraste.py images/image1.pgm \
  --executable ./bin/Constraste_OpenMP --iterations 10
```

Le graphique est enregistré dans
`results/graph/image1_openmp_threads.png`. Pour limiter le nombre maximal de
threads testés :

```bash
python3 benchmark_contraste.py images/image1.pgm \
  --executable ./bin/Constraste_OpenMP --openmp-max-threads 8
```

L'aide complète est disponible avec :

```bash
python3 benchmark_contraste.py --help
```
