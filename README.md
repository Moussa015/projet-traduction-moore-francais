# Traduction mooré ↔ français

Projet de master : un traducteur dans les deux sens, avec les corpus, la méthode, les scores et une démo. Les chiffres du rapport sont ceux produits par les scripts, pas des estimations.

## Ce qu'il y a dans le dossier

| Chemin | Rôle |
| --- | --- |
| `docs/note_methodologie.pdf` | Note de 2 pages, écrite avant de figer les scores de test |
| `docs/fiches_corpus.pdf` | Quatre fiches : source, taille, domaine, licence, qualité |
| `docs/rapport.pdf` | Résultats, 30 erreurs, limites |
| `data/processed/*.tsv` | Train nettoyé, dev, test, et le train avant filtre |
| `src/prepare_data.py` | Vérifie les fichiers, retire les fuites du train, écrit les TSV |
| `src/translate_nllb.py` | NLLB-200 distilled 600M, zéro-shot, GPU si présent, sinon CPU int8 |
| `docs/Soutenance_Moore_Francais.pptx` | Présentation, 13 pages |
| `docs/explication_diapositives.pdf` | Explication détaillée de chaque page |
| `src/train_tiny.py` | Petit Transformer entraîné de zéro |
| `src/evaluate.py` | sacreBLEU, chrF et chrF++, avec la signature |
| `src/analyze_errors.py` | Comptes automatiques et 30 phrases à classer |
| `demo/app.py` | Interface locale, avec l'avertissement demandé |
| `notebooks/projet_moore_francais.ipynb` | Même pipeline, exécutable |

Le sujet du cours est le PDF à la racine.

## Reproduire

Python 3.12. Depuis la racine du projet :

```bash
pip install -r requirements.txt
python src/prepare_data.py
python src/translate_nllb.py
python src/train_tiny.py --direction fr-mos --out resultats/tiny/fr-mos
python src/train_tiny.py --direction mos-fr --out resultats/tiny/mos-fr
python src/train_tiny.py --direction fr-mos --train data/processed/train_before_filter.tsv --out resultats/tiny/fr-mos-avant-filtre
python src/evaluate.py
python src/analyze_errors.py
python demo/app.py
```

`translate_nllb.py` utilise les poids déjà convertis dans `models/nllb-600M-int8`. S'ils n'y sont pas, le script convertit `models/nllb-600M-hf` (ou télécharge `facebook/nllb-200-distilled-600M`). Le code choisit la carte graphique NVIDIA s'il y en a une, sinon le processeur en int8. Les scores du rapport ont été produits sur un portable sans GPU (Intel i7-1065G7, 24 Go).

Le test n'est pas utilisé pour choisir le modèle. L'arrêt du petit Transformer regarde 120 phrases de dev.

## Licences

- MAFAND-MT : traductions en CC BY-NC 4.0 (Adelani et al., 2022). Les articles français gardent la licence de leur site.
- FLORES-200 : CC BY-SA 4.0. Évaluation seulement, pas d'entraînement.
- Bitexte miné NLLB (OPUS) : ODC-By pour la base. Il n'est pas dans le jeu d'entraînement, et le fichier brut n'est pas à republier tel quel si les textes sources l'interdisent. L'audit (taille, 30 lignes, recouvrement avec le test) est dans `data/stats/audit.json`.
- Le corpus Glosbe (`cidjeu/french-moore-parallel`) est écarté : traduction automatique, licence « other ».

## Démo

`python demo/app.py` ouvre http://127.0.0.1:7860. L'avertissement reste affiché : traduction automatique expérimentale, à vérifier par un locuteur. Le modèle a vu surtout de la presse. Il ne sert pas à une décision.
