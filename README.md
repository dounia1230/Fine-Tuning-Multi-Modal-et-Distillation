<div align="center">

# Fine-tuning multimodal — extraction de factures

**Apprendre à Qwen2.5-VL-3B à lire une image de facture et à renvoyer un JSON structuré, avec LoRA.**

[Résultats](#résultats) • [Installation](#installation) • [Dataset](#dataset) •
[Utilisation](#utilisation) • [Fonctionnement](#fonctionnement)

</div>

---

Ce projet de TP fine-tune le modèle vision-langage
[Qwen/Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct)
pour extraire les données d'une facture (numéro, dates, fournisseur, client, lignes,
totaux, TVA) directement depuis son image. Le notebook mesure le modèle de base,
l'entraîne avec LoRA via `trl.SFTTrainer`, puis compare les scores avant et après.

## Résultats

Sur les 30 factures du jeu de test, après 2 époques :

| Métrique         | Avant (%) | Après (%) | Gain (points) |
|------------------|----------:|----------:|--------------:|
| JSON strict      |    100.00 |    100.00 |          0.00 |
| Champs exacts    |     98.47 |     99.75 |         +1.29 |
| Facture exacte   |     63.33 |     93.33 |        +30.00 |
| Numéro exact     |    100.00 |    100.00 |          0.00 |
| TTC exact        |    100.00 |    100.00 |          0.00 |
| Lignes exactes   |     73.33 |     93.33 |        +20.00 |

La meilleure validation loss (0.0024) est atteinte à la fin de la 2ᵉ époque.
« Facture exacte » signifie que tout le JSON prédit est identique à la cible.

## Installation

Prérequis : [uv](https://docs.astral.sh/uv/), Python 3.11, et idéalement un GPU NVIDIA.

```bash
git clone https://github.com/dounia1230/Fine-Tuning-Multi-Modal-et-Distillation.git
cd Fine-Tuning-Multi-Modal-et-Distillation
uv sync
```

`uv sync` crée `.venv` et installe toutes les dépendances depuis `uv.lock`.
PyTorch est installé dans sa version CUDA 12.8 (index `pytorch-cu128` dans
[pyproject.toml](./pyproject.toml)), compatible avec les GPU RTX série 50.

Vérifier que le GPU est détecté :

```bash
uv run python -c "import torch; print(torch.cuda.is_available())"
```

Le notebook fonctionne aussi sur Apple Silicon (`mps`) ou CPU, mais l'entraînement
y sera très lent. Avec 8 Go de VRAM, l'entraînement tient grâce au batch de 1,
à l'accumulation de gradient et au gradient checkpointing.

## Dataset

Le dataset n'est **pas inclus** dans ce dépôt. Placez-le dans un dossier `factures/`
à la racine :

```text
factures/
├── images/            # facture_00001.jpg … (300 images)
├── train.jsonl        # 240 factures
├── validation.jsonl   # 30 factures
└── test.jsonl         # 30 factures
```

Chaque ligne des fichiers `.jsonl` associe une image à son JSON attendu :

```json
{
  "image": "images/facture_00184.jpg",
  "label": {
    "numero": "FAC-2026-00184",
    "date": "2026-03-12",
    "date_echeance": "2026-04-26",
    "mode_paiement": "Virement",
    "devise": "MAD",
    "fournisseur": { "nom": "Melora Distribution SARL", "adresse": "156, rue des Orangers", "ville": "Safi" },
    "client": { "nom": "Azurio Design SARL", "adresse": "112, boulevard des Arts", "ville": "Fès" },
    "lignes": [
      { "designation": "Multiprise 6 prises", "quantite": 10, "prix_unitaire_ht": 112.0, "montant_ht": 1120.0 }
    ],
    "total_ht": 15889.2,
    "taux_tva": 20,
    "montant_tva": 3177.84,
    "total_ttc": 19067.04
  }
}
```

## Utilisation

Ouvrez [factures_fine_tuning_multimodal.ipynb](./factures_fine_tuning_multimodal.ipynb)
dans VS Code et choisissez le kernel `.venv`, ou lancez Jupyter :

```bash
uv run --with jupyter jupyter lab
```

Exécutez ensuite les cellules dans l'ordre. Pour un essai rapide (8 factures
d'entraînement, 2 de validation et de test, 1 époque), passez `RAPIDE = True`
dans la première cellule : les sorties iront dans `resultats_essai/`.

Le notebook écrit dans `resultats/` :

| Fichier            | Contenu                                         |
|--------------------|-------------------------------------------------|
| `checkpoints/`     | Meilleur checkpoint d'entraînement              |
| `adaptateur/`      | Adaptateur LoRA et processeur, à recharger      |
| `historique.csv`   | Historique des loss d'entraînement et validation |
| `comparaison.csv`  | Scores avant / après fine-tuning                |
| `comparaison.png`  | Graphique de comparaison                        |

Pour prédire sur une nouvelle facture, la dernière section recharge le modèle de base,
y applique l'adaptateur et appelle `predire` :

```python
net = PeftModel.from_pretrained(model, "resultats/adaptateur").eval()
texte, tronque = predire(net, Path("ma_facture.jpg"))
print(texte)  # JSON de la facture
```

## Fonctionnement

1. **Données** — chaque facture devient un exemple conversationnel : prompt système
   (règles de format JSON), image + « Extrais les données de cette facture. »,
   puis la réponse attendue en JSON compact.
2. **Modèle** — Qwen2.5-VL-3B-Instruct en float16, images limitées à
   768 × 28 × 28 pixels.
3. **Référence** — inférence du modèle de base sur le jeu de test.
4. **Entraînement** — LoRA (`r=8`, `alpha=16`, sur `q_proj` et `v_proj`),
   2 époques, learning rate 1e-4, batch 1 × accumulation 4, perte calculée
   uniquement sur la réponse (`completion_only_loss`). Le meilleur checkpoint
   est choisi sur la validation loss.
5. **Évaluation** — prédictions et cibles sont normalisées (dates en `AAAA-MM-JJ`,
   montants en nombres), aplaties en feuilles, puis comparées champ par champ.

### Métriques

| Métrique        | Définition                                                   |
|-----------------|--------------------------------------------------------------|
| JSON strict     | La sortie est un objet JSON valide                           |
| Champs exacts   | Part des champs identiques entre prédiction et cible         |
| Facture exacte  | Tous les champs sont identiques                              |
| Numéro exact    | Le numéro de facture est correct                             |
| TTC exact       | Le total TTC est correct                                     |
| Lignes exactes  | Toutes les lignes d'articles sont correctes                  |

## Stack

PyTorch · Transformers · PEFT (LoRA) · TRL · Datasets · pandas · matplotlib · uv

---

<div align="center">

**Un VLM de 3 milliards de paramètres qui transforme une photo de facture en JSON exploitable.**

[Signaler un bug](https://github.com/dounia1230/Fine-Tuning-Multi-Modal-et-Distillation/issues) •
[Notebook](./factures_fine_tuning_multimodal.ipynb)

</div>
