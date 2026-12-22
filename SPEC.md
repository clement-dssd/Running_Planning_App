```markdown
# Spécification V1 — Appli Plan Running Agentique

## Objectif
Construire un agent IA capable de **créer, suivre et adapter** un plan d'entraînement de course à pied sur plusieurs semaines, accessible depuis un mobile via une API légère.

## Scénarios V1 (dans le périmètre)

### 1. Initialisation du profil et génération du plan
- L'utilisateur renseigne son profil :
  - Objectif (distance cible : 5 km, 10 km, semi-marathon, marathon + date ou nombre de semaines)
  - Niveau de base (VMA estimée ou record récent)
  - Disponibilités (nombre de séances par semaine, ex. 3 à 5, et jours préférés)
- L'agent génère un plan structuré semaine par semaine (séances : footing/EF, fractionné/VMA, allure spécifique, sortie longue, récupération).

### 2. Suivi et retour de séance
- Après une séance, l'utilisateur enregistre son retour :
  - Statut : `faite`, `raccourcie`, `sautée`
  - Volume/durée réelle effectuée
  - Ressenti (RPE de 1 à 10)
  - Note libre (ex. fatigue, météo, douleur au mollet)

### 3. Adaptation dynamique du plan
- À partir d'un retour de séance ou d'une contrainte ponctuelle (ex. séance manquée, fatigue élevée, douleur légère), l'agent adapte **de manière ciblée** le reste de la semaine en cours ou la semaine suivante.
- L'adaptation respecte obligatoirement les règles métier :
  - Pas deux séances intenses (fractionné/seuil/allure spé) deux jours consécutifs.
  - Augmentation du volume hebdomadaire plafonnée à +10 % par rapport à la semaine précédente (sauf semaine de reprise/affûtage/assimilation). Exception à la création du plan : le plafond s'applique aux cibles, et le volume généré est accepté à ±15 % de sa cible.
  - Réduction de charge et message de prudence si RPE >= 9 répété ou mention de douleur.

## Hors périmètre V1
- Intégrations externes (Strava, Google Calendar, Garmin/export GPX).
- Authentification multi-utilisateurs complexe (un accès simple par clé/token suffit pour la V1 perso).
- Base vectorielle / RAG.
- Application mobile native (une interface web responsive ou appel API/Telegram viendra dans un second temps).

## Critères de réussite de la V1
- Les calculs d'allures et les validations de charge sont couverts par des tests unitaires `pytest` qui passent.
- Le plan et les retours sont persistés en base SQLite (ne sont pas perdus au redémarrage).
- Un scénario complet *« Création → Retour séance sautée / douleur → Adaptation »* fonctionne de bout en bout via FastAPI.