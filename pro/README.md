# DeepScan : détection d'images générées ou manipulées

## Installation
    pip install -r requirements.txt
    cp .env.example .env      # puis renseigner GROQ_API_KEY

## Lancement
    python main.py chemin/image.jpg
    streamlit run streamlit_app.py
    pytest

## Graphe
réception → 7 analyses parallèles → fusion → superviseur (LLM) → validation humaine si nécessaire → rapport

## Entraîner le classifieur (GPU, par ex. Colab)
    python -m deepscan.data.prepare_images --out data/processed
    python -m deepscan.evaluation.train_classifier --data data/processed --epochs 5

Sans `models/image_classifier.pt`, le verdict reste INDETERMINE et un humain décide.

## Limites
- Images uniquement. L'audio et la vidéo ont leur préparation de données, pas leur analyse.
- Les seuils 0,2 / 0,8 de la fusion sont choisis à la main, à calibrer sur la validation.
- Le superviseur commente, il ne décide pas.
- L'évaluation ELA sur CASIA est biaisée par la compression JPEG, différente entre les deux classes.
- La pause pour validation humaine est gardée en mémoire : elle est perdue si le programme s'arrête.
