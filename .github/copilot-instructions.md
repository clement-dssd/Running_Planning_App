# Instructions de développement — Appli Planning Running Agentique

## Stack technique imposée
- **Langage :** Python 3.12+ (typage strict obligatoire avec type hints modernes)
- **Modélisation & validation :** Pydantic v2
- **Orchestration IA :** LangChain + LangGraph (gestion d'état structurée)
- **API :** FastAPI
- **Persistance (V1) :** SQLite (via `sqlite3` ou SQLAlchemy, conçu pour être facilement migrable vers PostgreSQL)
- **Tests :** pytest

## Principes d'architecture (non négociables)
1. **Séparation stricte calculs métier / LLM :**
   - Tous les calculs (zones d'allures à partir de la VMA ou d'un record, volume hebdomadaire, progression de charge max +10 %, vérification de récupération) doivent être implémentés en **fonctions Python pures et déterministes** dans `app/tools/`.
   - Le LLM ne doit **jamais** calculer ou deviner les allures ou les charges lui-même : il appelle systématiquement les tools.
2. **Sorties structurées :**
   - Utiliser des modèles Pydantic v2 pour toutes les entrées/sorties de l'API, des tools et du state LangGraph.
3. **Garde-fous sécurité :**
   - En cas de mention de douleur aiguë ou de blessure, l'agent doit proposer une réduction/arrêt temporaire et rappeler de consulter un professionnel de santé (médecin/kiné).
   - Empêcher deux séances intenses consécutives et tout saut de volume hebdomadaire supérieur à 10 % sans validation explicite.
4. **Simplicité V1 :**
   - Pas de sur-ingénierie. Code lisible, modulaire, fonctions courtes et documentées (docstrings concises).

## Arborescence cible
```text
app/
  models.py        # Schémas Pydantic (ProfilCoureur, Seance, SemaineEntrainement, RetourSeance, Plan)
  tools/
    running_calc.py # Fonctions pures (calcul d'allures, charge, règles de sécurité)
  agent.py         # Graphe LangGraph, état et appels aux tools
  storage.py       # Persistance SQLite (profil, plan, logs de séances)
  main.py          # API FastAPI
tests/
  test_tools.py    # Tests unitaires sur les calculs et règles métier
  test_api.py      # Tests d'intégration légers sur les endpoints (à ajouter en phase 2)
```

## Workflow Git & branches
- Ne jamais commiter directement sur `main` pour les tâches de développement.
- Toujours travailler sur une branche dédiée nommée avec un préfixe clair : `feat/<nom>`, `fix/<nom>` ou `chore/<nom>` (ex. `feat/init-skeleton`).
- Ouvrir une Pull Request ciblée sur `main` une fois la tâche terminée, sans toucher à des fichiers hors périmètre.
