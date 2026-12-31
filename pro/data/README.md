# Données DeepScan

Les données ne sont pas versionnées (plusieurs Go). On les reconstruit à l'identique avec les scripts
de `deepscan/data/`. Chaque script écrit un dossier `split/label/` par média et un manifeste CSV.

| Média | Source | Après préparation |
|---|---|---|
| Images | [julienlucas/midjourney-dalle-sd-dataset](https://huggingface.co/datasets/julienlucas/midjourney-dalle-sd-dataset) (Hugging Face) | 5 630 images, JPEG q95, 512×512 |
| Audio | [Fake-or-Real, for-2sec](https://bil.eecs.yorku.ca/datasets/) (York University) | 3 000 WAV, 16 kHz mono, 2 s |
| Vidéo | [nanduncs/1000-videos-split](https://www.kaggle.com/datasets/nanduncs/1000-videos-split) (Kaggle, visages FF++ / Celeb-DF) | 1 002 clips MP4, 5 img/s, 256×256 |

## Lancer la préparation

```bash
pip install -r requirements.txt
python -m deepscan.data.prepare_images --out data/processed
python -m deepscan.data.prepare_audio  --out data/processed
python -m deepscan.data.prepare_video  --out data/processed   # KAGGLE_USERNAME et KAGGLE_KEY requis
```

Sur Colab, le notebook `notebooks/01_preparation_donnees.ipynb` fait la même chose et écrit sur le Drive.

## Choix faits pour éviter les raccourcis

Un détecteur peut apprendre une différence de format au lieu des traces de génération. On a donc :

- **Images** : même compression pour les deux classes (JPEG qualité 95), recadrage central sans redimensionnement,
  métadonnées EXIF non recopiées. Les images de moins de 512 px sont écartées (370, surtout des fausses).
- **Audio** : rééchantillonnage commun (16 kHz, mono, 2 s exactement, WAV 16 bits) et tirage équilibré.
- **Vidéo** : regroupement des images par vidéo ; les 4 vidéos présentes dans deux splits sont retirées
  pour éviter qu'une même vidéo serve à l'entraînement et au test ; mêmes réglages d'encodage pour les deux classes.

## Répartition

| | Images | Audio | Vidéo |
|---|---|---|---|
| train (real / fake) | 1 988 / 1 768 | 1 000 / 1 000 | 375 / 375 |
| validation | 493 / 445 | 250 / 250 | 66 / 66 |
| test | 495 / 441 | 250 / 250 | 60 / 60 |
