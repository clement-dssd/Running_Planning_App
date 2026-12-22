# Running_Planning_App

## Planification des séances

La création d'un plan nécessite le volume de course actuel en kilomètres par
semaine. Le chat le demande s'il manque ; l'API accepte également le champ
`volume_base_hebdomadaire_km` comme volume déclaré. Le volume du profil est
prioritaire s'il est renseigné. Un volume inférieur à 6 km par séance reste
inchangé et donne lieu à un avertissement plutôt qu'à une hausse brutale.

Les séances sont constituées de blocs ; leurs distances et durées sont
calculées en Python. Les récupérations sont comptées **entre** les répétitions :
le trot ajoute de la distance à l'allure EF, tandis que la marche et l'arrêt
ajoutent uniquement de la durée. Les cibles hebdomadaires standard progressent de
10 % au maximum ; des semaines d'assimilation et d'affûtage réduisent la charge.
À la création, le volume d'une semaine est accepté à ±15 % de sa cible (un seul
nouvel essai) : deux semaines consécutives peuvent donc s'écarter de plus de 10 %.
Les retours et le chat ne peuvent pas ajouter de volume au-delà de ce plafond.
Les repères indicatifs de volume par VMA ou objectif ne remplacent pas le
volume actuel et ne constituent pas une recommandation personnalisée.
Le temps objectif est facultatif (`temps_objectif_s`, en secondes) ; seuls les
repères explicitement définis sont affichés, les autres restent indéterminés.

## Déploiement sur Railway

L'application est déployée depuis le `Dockerfile` à la racine. Elle écoute sur le
port `PORT` fourni automatiquement par Railway, avec un repli local sur `8000`.
L'endpoint de vérification de santé est `/health`.

1. Crée un projet Railway et déploie ce dépôt depuis GitHub. Railway détecte et
   construit le `Dockerfile` à la racine.
2. Dans le service de l'application, ajoute un **Volume** et définis son point de
   montage sur `/data`. Attache le volume au service qui exécute l'API.
3. Dans les variables du service, configure :

   | Variable | Valeur |
   | --- | --- |
   | `DATABASE_PATH` | `/data/running_coach.db` |
   | `LLM_PROVIDER` | `google_genai` |
   | `LLM_MODEL` | `gemini-3.5-flash-lite` |
   | `GEMINI_API_KEY` | Ta clé Gemini, enregistrée comme variable secrète |
   | `APP_USER` | Identifiant HTTP Basic facultatif (par défaut `admin`) |
   | `APP_PASSWORD` | Mot de passe HTTP Basic, enregistré comme variable secrète |

   Railway injecte `PORT`; ne le définis pas manuellement. Le chemin de la base
   doit rester sous `/data`, sinon SQLite écrira dans le système de fichiers
   éphémère du conteneur et les données ne survivront pas à un redéploiement.
   L'application crée automatiquement le répertoire parent du fichier SQLite.
   Définis un mot de passe fort pour protéger l'interface, la documentation et
   l'API ; sans `APP_PASSWORD`, l'accès est libre. L'endpoint `/health` reste
   accessible sans authentification. Utilise HTTPS : HTTP Basic transmet les
   identifiants à chaque requête.
4. Configure le health check du service sur `/health`, puis déploie. Après le
   démarrage, l'API et sa documentation sont accessibles sur le domaine Railway
   du service, à `/docs`.

### Développement local

Copie `.env.example` vers `.env` et utilise le chemin local fourni
(`./data/running_coach.db`). Pour lancer sans Docker :

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```
