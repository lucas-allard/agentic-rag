# Feature Plan: Agentic RAG V1 Fiable

- Status: Draft
- Slug: agentic-rag-v1-fiable
- Sources: `etat_des_lieux.md` | `implementation_plan.md` | codebase review

## Summary
- Recaler la V1 sur un objectif de confiance: retrieval robuste, filtres métier fiables, citations structurées, UX source exploitable.
- Reporter les briques "agentiques" avancées tant que la base documentaire n'est pas vérifiable de bout en bout.
- Organiser le travail en 2 phases: `V1 fiable` puis `V1.1 agentique utile`.

## Release Freeze Note
- Commande de sync canonique: depuis `backend/`, exécuter `uv run python scripts/sync_documents.py data/documents`.
- Comportement d'archive: la resynchronisation est non destructive; les documents absents du corpus sont archivés via `is_active=false` et les `document_id` sont préservés pour les documents inchangés.
- Limite connue: l'extraction des métadonnées reste partielle sur certains PDF; `report_date`, `reference`, `client` et `expert` peuvent rester `null` si le texte source ne les expose pas clairement.

## Confirmed Inputs
- Le projet cible un cabinet d'expertise industrielle qui interroge des centaines de PDF textuels.
- Le socle technique actuel est déjà en place: FastAPI, PostgreSQL + pgvector, LangGraph, frontend Next.js.
- Le code actuel contient déjà une ingestion, une recherche sémantique, une tentative de recherche hybride, un chat SSE et un frontend fonctionnel.
- Les écarts majeurs portent sur la fiabilité réelle du retrieval, des métadonnées, des citations, de l'OCR et de l'évaluation.

## Assumptions
- Le volume documentaire reste compatible avec PostgreSQL + pgvector sans moteur externe dédié.
- La priorité produit est la traçabilité et la confiance expert avant l'automatisation multi-étapes.
- Les PDF scannés existent mais ne représentent pas le premier cas de succès à sécuriser.
- Le frontend actuel peut être étendu sans refonte structurelle.

## Technical Approach
- Impacted areas:
  - `backend/app/api/chat.py`
  - `backend/app/api/documents.py`
  - `backend/app/agent/graph.py`
  - `backend/app/agent/tools.py`
  - `backend/app/ingestion/*`
  - `backend/app/models/document.py`
  - `backend/app/models/chunk.py`
  - `backend/app/retrieval/*`
  - `backend/app/services/citation.py`
  - `backend/scripts/sync_documents.py`
  - `frontend/src/app/page.tsx`
  - `frontend/src/lib/useChat.ts`
- Interface changes:
  - Ajouter un contrat SSE explicite pour les sources et les états de clarification.
  - Remplacer le parsing heuristique des citations par des payloads structurés.
  - Introduire une navigation source basée sur `document_id`, pages et extraits, pas sur du markdown généré.
- Data or schema implications:
  - Corriger le mapping `report_date` et envisager un vrai type `date`.
  - Persister toutes les métadonnées utiles (`expert`, `is_scanned`, éventuellement `extra_metadata`).
  - Alimenter `search_vector` de façon fiable à l'ingestion.
  - Stocker les citations dans `messages.metadata`.
- Background jobs or async work:
  - Centraliser l'ingestion dans un service réutilisable par l'API et le script de sync.
  - Prévoir l'OCR Docling comme branche secondaire, activable après stabilisation du flux texte.
- Compatibility notes:
  - Préserver les endpoints existants autant que possible.
  - Tolérer une migration de schéma si `report_date` passe en vrai type `date`.

## Phase 1: V1 Fiable
- Goal:
  - Livrer un assistant documentaire fiable et vérifiable de bout en bout, même avec une surface agentique réduite.
- Scope:
  - Unifier l'ingestion dans un service partagé.
  - Corriger la persistance des métadonnées (`report_date`, `expert`, `is_scanned`).
  - Générer et indexer réellement `search_vector`.
  - Rendre les filtres métier réellement fonctionnels, notamment les dates.
  - Structurer les citations dans l'état agent, la réponse SSE et la persistance des messages.
  - Aligner le frontend sur ce contrat structuré.
  - Corriger les tests cassés et ajouter de vrais tests d'intégration sur un petit corpus PDF local.
- Boundaries:
  - Garder `search_documents` et `filter_by_metadata` comme outils prioritaires.
  - Ne pas investir encore dans l'auto-critique, le reranking ou les outils métier complexes.
- Exit criteria:
  - Le retrieval hybride fonctionne réellement.
  - Les réponses affichent des sources exploitables sans parsing fragile.
  - Un expert peut remonter de la réponse au document et à la page.
  - Les tests backend repassent au vert et couvrent le chemin réel ingestion -> retrieval -> réponse.

## Phase 2: V1.1 Agentique Utile
- Goal:
  - Ajouter de la valeur métier agentique une fois la couche de confiance stabilisée.
- Scope:
  - Implémenter réellement `get_document_summary` et `compare_documents`.
  - Faire de `ask_user_clarification` une vraie boucle UX, pas seulement un marqueur texte.
  - Ajouter le fallback OCR Docling pour les scans.
  - Introduire un reranker seulement après stabilisation du retrieval hybride.
  - Ajouter observabilité réelle (LangSmith ou équivalent) et jeu d'évaluation métier.
  - Finaliser l'expérience source avancée: viewer PDF/page et feedback exploitable.
- Boundaries:
  - Pas de sophistication agentique ouverte sans mesure de gain.
  - Chaque ajout doit être justifié par un cas d'usage expert et une validation mesurable.
- Exit criteria:
  - Les outils avancés répondent à des cas métier réels.
  - Les clarifications utilisateur sont gérées proprement dans l'interface.
  - L'OCR étend la couverture documentaire sans dégrader la stabilité.
  - Les métriques retrieval/réponse permettent de piloter les itérations.

## Risks and Unknowns
- Les vrais rapports peuvent révéler des structures de PDF plus hétérogènes que prévu.
- La qualité des métadonnées extraites peut être insuffisante pour supporter les filtres métier sans heuristiques supplémentaires.
- Le passage de `report_date` en vrai type `date` peut nécessiter une migration de données.
- Le viewer PDF peut imposer des choix de sécurité et de distribution des fichiers.
- Le reranking pourrait masquer un retrieval de base encore imparfait si ajouté trop tôt.

## Validation Strategy
- Unit:
  - Ingestion metadata mapping.
  - Population `search_vector`.
  - Filtres date/client/type/machine.
  - Format et déduplication des citations.
- Integration:
  - Ingestion d'un corpus de test PDF.
  - Requêtes retrieval avec attentes de documents/pages.
  - SSE chat avec citations structurées.
- Contract:
  - Payload SSE versionné pour `chunk`, `tool_start`, `sources`, `clarification`, `done`, `error`.
  - Contrat frontend/backend sur les rôles de message et les citations.
- Manual:
  - Vérification métier sur un lot de rapports réels.
  - Parcours réponse -> source -> page PDF.
  - Cas ambigu nécessitant clarification.

## Rollout and Observability
- Logging/metrics:
  - Temps d'ingestion par document.
  - Nombre de chunks parents/enfants.
  - Nombre de résultats retrieval par branche sémantique/full-text.
  - Taux de réponses avec sources structurées.
- Migration or rollout notes:
  - Introduire les changements de schéma avant de réindexer.
  - Prévoir un re-run complet d'ingestion si la stratégie FTS change.
- Recovery notes:
  - Garder la possibilité de retomber sur la recherche sémantique seule temporairement.
  - Protéger l'ingestion contre les commits partiels en cas d'échec embedding/OCR.

## Task Planning Notes
- Likely parallelizable areas:
  - Backend retrieval/indexation.
  - Backend citations/SSE contract.
  - Frontend source rendering et rôle message.
- Shared files or merge hotspots:
  - `backend/app/api/chat.py`
  - `backend/app/agent/tools.py`
  - `backend/app/retrieval/vector_store.py`
  - `backend/app/retrieval/hybrid_search.py`
  - `frontend/src/app/page.tsx`
  - `frontend/src/lib/useChat.ts`
- Recommended ownership split:
  - Slice 1: ingestion + schéma + indexation.
  - Slice 2: chat/citations/contrat API.
  - Slice 3: frontend source UX.
  - Slice 4: évaluation + observabilité.

## Closure Plan: 3 Release-Blocking Chantiers

### Goal
- Fermer la V1 fiable sur un état réellement livrable, sans régressions cachées.
- Éliminer les trois zones qui empêchent encore une exploitation sereine en environnement de dev et de recette.
- Préserver l'historique des conversations autant que possible.

### Recommended Order
1. Isoler les tests de la base de dev.
2. Fiabiliser l'extraction des métadonnées du corpus réel.
3. Verrouiller la stratégie de réindexation et l'historique.

### Common Assumptions
- Une base PostgreSQL dédiée aux tests est acceptable.
- Le corpus V1 reste local et contrôlé, donc l'identité d'un document peut être stabilisée par son chemin d'accès normalisé.
- Le champ `report_date` doit rester exploitable comme date métier, même si le PDF source est hétérogène.
- Les PDF scannés restent hors du chemin critique de clôture.

### Chantier 1: Isoler complètement les tests de la base de dev

#### Objective
- Faire en sorte que les tests ne modifient jamais la base utilisée par le front, la synchro du corpus réel ou les conversations de recette.

#### Current Failure Mode
- Certains tests appellent les endpoints FastAPI avec une vraie session applicative.
- Le backend importe les settings et crée ses connexions au démarrage, donc les tests peuvent écrire dans la base courante si l'environnement n'est pas explicitement séparé.
- Les suites de test laissent aujourd'hui des `documents` et `chunks` temporaires dans la base de développement.

#### Technical Approach
- Introduire une configuration de test explicite, distincte de la config de dev.
- Pointer les tests vers une base `agentic_rag_test` ou équivalent, pas vers la base de travail.
- Charger la configuration de test avant l'import de l'application FastAPI, pour éviter qu'un `engine` global soit créé avec les mauvaises valeurs.
- Centraliser les fixtures de base dans `backend/tests/conftest.py` pour que:
  - les tests API utilisent une session isolée;
  - les tests d'intégration n'écrivent jamais dans la base de dev;
  - les données soient nettoyées de façon reproductible entre les tests ou les modules.
- Garder un second niveau de protection avec des transactions rollbackées ou des truncates contrôlés, mais ne pas s'y fier comme seule barrière.

#### Implementation Boundaries
- Changer le minimum nécessaire côté application pour permettre l'injection de la base de test.
- Éviter de dupliquer la logique DB dans les tests.
- Ne pas mélanger la config de dev et la config de test dans `settings` global sans mécanisme de surcharge explicite.

#### Validation Strategy
- `pytest -q` doit passer sans laisser d'artefacts dans la base de dev.
- Un avant/après sur `documents` et `chunks` doit rester identique dans la base de travail.
- Aucun document sous `/tmp/pytest-*` ne doit rester dans la base courante après la suite.

#### Risks
- Le code actuel crée plusieurs objets globaux à l'import, donc un simple override trop tardif sera insuffisant.
- Certains tests peuvent encore dépendre implicitement de la vraie base si les fixtures ne couvrent pas tous les chemins.

#### Merge Hotspots
- `backend/app/database.py`
- `backend/app/config.py`
- `backend/tests/conftest.py`
- `backend/tests/test_api.py`
- `backend/tests/test_retrieval.py`
- `backend/tests/test_ingestion.py`

### Chantier 2: Fiabiliser l'extraction des métadonnées du vrai corpus

#### Objective
- Obtenir des métadonnées métier suffisamment stables pour les filtres et la recherche documentaire.
- Remplir correctement `reference`, `report_date`, `client`, `expert`, `machine`, `sinister_type` quand le document les contient.

#### Current Failure Mode
- Le corpus réel est indexé, mais les champs métier clés restent souvent `NULL`.
- Le pipeline dépend trop d'une extraction LLM unique, alors que le PDF contient des signaux plus déterministes.
- Une date mal parsée se perd au lieu d'être conservée comme valeur brute exploitable.

#### Technical Approach
- Mettre une hiérarchie d'extraction claire:
  1. règles déterministes sur les premières pages et les zones de titre;
  2. extraction regex sur les motifs connus;
  3. fallback LLM strictement borné;
  4. fallback final `null` + conservation de la valeur brute.
- Traiter `report_date` comme un champ métier structuré:
  - convertir en `date` quand c'est possible;
  - conserver la forme originale dans `extra_metadata.report_date_raw` si la conversion échoue.
- Ajouter une provenance minimale par champ dans `extra_metadata` ou un bloc dédié, pour savoir d'où vient la valeur.
- Garder le niveau de confiance séparé du contenu lui-même; ne pas injecter de logique métier dans le texte des chunks.
- Ajouter des tests sur:
  - le PDF réel du corpus;
  - des PDFs synthétiques représentant les variantes de date et de référence.

#### Implementation Boundaries
- Le parsing doit rester dans la couche ingestion/metadata, pas dans l'agent.
- La normalisation de date doit être déterministe et testable.
- L'OCR reste hors scope de clôture; on ne l'utilise pas pour masquer un problème d'extraction du flux texte.

#### Validation Strategy
- Sur le PDF réel, vérifier que les champs métiers attendus sont soit présents soit explicitement absents avec fallback brut.
- Vérifier que les filtres `date_from`, `date_to`, `client`, `machine`, `sinister_type`, `reference` exploitent les bonnes valeurs.
- Faire un test de réindexation local et confirmer que les métadonnées finales sont identiques d'une exécution à l'autre.

#### Risks
- Les rapports réels peuvent avoir des mises en page trop variées pour une extraction purement heuristique.
- Un LLM peut rendre la qualité plus variable qu'une règle déterministe si on lui laisse trop de latitude.
- La qualité de la métadonnée est liée à la qualité du texte extrait en amont.

#### Merge Hotspots
- `backend/app/ingestion/metadata.py`
- `backend/app/ingestion/service.py`
- `backend/app/api/documents.py`
- `backend/scripts/sync_documents.py`
- `backend/tests/test_ingestion.py`

### Chantier 3: Verrouiller la stratégie de réindexation et l'historique

#### Objective
- Pouvoir réindexer le corpus sans casser les conversations existantes ni les sources persistées.
- Définir un comportement de sync explicite pour les ajouts, suppressions et mises à jour de fichiers.

#### Recommended Product Decision
- Préserver les `document_id` existants autant que possible.
- Ne pas baser la réindexation courante sur un `delete + insert` destructif pour les documents inchangés.
- Privilégier un modèle `upsert / replace chunks / keep identity` plutôt qu'une reconstruction qui invalide l'historique.

#### Technical Approach
- Stabiliser l'identité d'un document par son chemin d'accès normalisé dans le corpus local, tant que ce corpus reste contrôlé.
- Au moment d'une resynchronisation:
  - si le fichier existe déjà et n'a pas changé, ne rien toucher;
  - si le fichier existe mais a changé, remplacer les chunks et mettre à jour le document en conservant son `id`;
  - si un fichier disparaît, le marquer comme archivé ou inactif plutôt que de supprimer la ligne si l'historique doit rester consultable.
- Introduire, si nécessaire, un champ de lifecycle explicite:
  - `archived_at` ou `is_active`;
  - éventuellement `version` si la réindexation doit être auditée.
- Faire en sorte que `open_url` et les `sources` stockés en base restent valides après une nouvelle synchro.
- Documenter clairement la différence entre:
  - sync incrémentale courante;
  - reindex complet de maintenance;
  - purge volontaire du corpus.

#### Implementation Boundaries
- La stratégie de reindex doit être codée dans le service de sync, pas dispersée entre l'API, le script et l'agent.
- Le chat ne doit pas devoir savoir si un document a été reindexé; il consomme des sources stables.
- Les suppressions physiques ne doivent être utilisées que si la perte d'historique est assumée explicitement.

#### Validation Strategy
- Créer une conversation avec une citation source, relancer une synchro, puis vérifier que le `document_id` et le lien source restent valides.
- Vérifier qu'une resynchronisation ne multiplie pas les documents ni les chunks.
- Vérifier qu'un fichier modifié remplace proprement les chunks sans casser les anciennes conversations.
- Documenter le comportement attendu en cas de suppression physique, d'archivage et de réindexation complète.

#### Risks
- Si on garde un `delete + insert`, l'historique perd sa fiabilité dès qu'un corpus est reconstruite.
- Si on passe à un vrai système de versioning, il faut un peu plus de schéma et de logique, mais la traçabilité devient meilleure.
- Le champ `filepath` peut suffire comme identité dans le contexte actuel, mais seulement si le corpus reste local et stable.

#### Merge Hotspots
- `backend/app/ingestion/service.py`
- `backend/scripts/sync_documents.py`
- `backend/app/api/documents.py`
- `backend/app/api/chat.py`
- `backend/app/retrieval/hybrid_search.py`
- `backend/app/models/document.py`

### Closure Exit Criteria
- Les tests tournent sur une base dédiée et ne polluent plus la base de dev.
- Les champs métiers du PDF réel sont fiables ou explicitement justifiés comme absents.
- La réindexation est répétable sans casser l'historique des sources persistées.
- Les conversations créées avant une synchronisation restent consultables après une nouvelle synchro.

### Rollout Notes
- Verrouiller d'abord la séparation `test` / `dev`, sinon les vérifications suivantes seront difficiles à interpréter.
- Faire ensuite un pass de contrôle sur les métadonnées du corpus réel, car elles alimentent directement la qualité du retrieval.
- Terminer par la stratégie d'historique et de réindexation, car c'est le point qui engage la stabilité du produit.

## Handoff Readiness
- Le plan clarifie que la priorité n'est pas "plus d'agent", mais "plus de confiance".
- Il est prêt pour une étape `$tasks-feature` si tu veux le transformer en séquencement d'implémentation détaillé.
- Les principaux risques avant implémentation sont la migration des métadonnées, la réalité du corpus PDF, l'isolation des tests et le design exact de la réindexation/historique.
