# DRN Océanographie

Travaux pratiques de deep learning appliqué à l'océanographie (données SHOM, GEBCO, HYCOM, REFMAR, OpenStreetMap, Sentinel-2). Chaque TP est décrit dans son propre `README.md`.

## Prérequis

- **[mise](https://mise.jdx.dev/)** : gestionnaire qui installe les outils du projet (`uv` 0.12.16, `bun` 1.4.2) et lance les tâches (`mise run ...`).
- **Git**, pour cloner le dépôt.
- **Python 3.14** : `uv` le télécharge automatiquement s'il est absent.
- **Connexion Internet** (ou accès via le proxy de votre entreprise, voir ci-dessous) pour :
  - les dépendances Python (PyPI) et les wheels PyTorch (`download.pytorch.org`) ;
  - les dépendances JavaScript (npm) ;
  - les données des TP (SHOM, GEBCO, REFMAR, Ifremer ERDDAP, OpenStreetMap, EOX).
- **GPU** facultatif : chaque entraînement a une variante `_cpu` (`mise run tp4_03_train_cpu`, etc.).

Mise en place avec mise :

```powershell
mise install          # installe uv et bun
mise run prepare      # uv sync + bun install
```

Sans mise, voir [Installation sans mise](#installation-sans-mise) : les mêmes commandes se tapent directement avec `uv` et `bun`.

## Derrière un proxy d'entreprise

Si votre réseau passe par un proxy qui intercepte le TLS (certificat signé par une autorité interne), suivez ces étapes avant l'installation.

1. **Déclarer le proxy** dans les variables d'environnement de votre session ou de votre profil utilisateur (pas dans le dépôt) :

   ```powershell
   $env:HTTP_PROXY  = "http://proxy.exemple.fr:8080"
   $env:HTTPS_PROXY = "http://proxy.exemple.fr:8080"
   $env:NO_PROXY    = "localhost,127.0.0.1"
   ```

   Si le proxy demande un identifiant, il est inscrit dans l'URL (`http://login:mot_de_passe@proxy...`). Ne committez jamais cette valeur.

2. **Faire confiance au magasin de certificats Windows/macOS.** Deux variables sont nécessaires : `UV_SYSTEM_CERTS=1` pour `uv` et `NODE_USE_SYSTEM_CA=1` pour `bun`. Le fichier `mise.toml` les définit, mais sans mise il faut les poser à la main (voir la section suivante). Les scripts Python qui téléchargent des données importent `truststore`, ce qui couvre `urllib` sans configuration supplémentaire.

3. **Limites connues** :
   - Les proxys imposant un script de configuration automatique (PAC) ou une authentification NTLM/Kerberos ne sont pas pris en charge par les scripts Python. Demandez à votre service informatique une URL de proxy directe.
   - Les téléchargements interrompus peuvent laisser un fichier incomplet. En cas d'erreur de format sur les données, supprimez le fichier concerné dans `data/` ou `data/raw/` et relancez la tâche.

4. **Téléchargement manuel** : si un téléchargement échoue malgré le proxy, les scripts (TP3, TP6) indiquent l'URL à récupérer et l'emplacement où déposer le fichier. Un fichier déposé à la main est ensuite utilisé sans nouveau téléchargement.

### Installation sans mise

Sans mise, rien ne définit les variables du projet. Chaque stagiaire doit donc les poser dans sa session avant les commandes `uv` et `bun`.

| Variable | Valeur | Rôle |
| --- | --- | --- |
| `UV_SYSTEM_CERTS` | `1` | `uv` fait confiance au magasin de certificats du système |
| `NODE_USE_SYSTEM_CA` | `1` | `bun` fait confiance au magasin de certificats du système |
| `HTTP_PROXY`, `HTTPS_PROXY` | URL du proxy | Accès réseau pour `uv`, `bun` et Python |
| `NO_PROXY` | `localhost,127.0.0.1` | Hôtes joignables sans passer par le proxy |

Définition pour la session courante :

```powershell
# PowerShell
$env:UV_SYSTEM_CERTS = "1"
$env:NODE_USE_SYSTEM_CA = "1"
```

```bat
:: invite de commandes (cmd)
set UV_SYSTEM_CERTS=1
set NODE_USE_SYSTEM_CA=1
```

```bash
# bash / zsh
export UV_SYSTEM_CERTS=1
export NODE_USE_SYSTEM_CA=1
```

Pour les rendre permanentes sous Windows, utilisez `setx UV_SYSTEM_CERTS 1` et `setx NODE_USE_SYSTEM_CA 1`, puis ouvrez un nouveau terminal (`setx` n'affecte pas la session courante). Les proxys se définissent de la même façon, par exemple `$env:HTTPS_PROXY = "http://proxy.exemple.fr:8080"`.

Commandes équivalentes à `mise run prepare` :

```powershell
uv sync                 # environnement Python (.venv)
bun install             # dépendances front-end (node_modules)
```

Pour un TP, `mise run tp2_01_explore` devient `uv run python TP2/explore.py` (le script se trouve dans le dossier du TP). Les front-ends se lancent avec `bun run dev` depuis leur dossier.

## Premiers pas

```powershell
mise run tp2_01_explore     # TP2 : exploration du fichier HYCOM SHOM
mise run tp4                # TP4 : tout le pipeline (télécharge, entraîne, teste, lance le site)
```

Liste complète des tâches : `mise tasks`.
