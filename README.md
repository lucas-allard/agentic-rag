# Agentic RAG — Zuhiatz Solutions

## Contexte
Assistant IA (Agentic RAG) conçu pour un cabinet d'expertise industrielle. L'agent interroge des rapports d'expertise (PDF) et fournit des réponses sourcées et traçables aux experts.

## Release V1 Fiable
- Commande de sync canonique: depuis `backend/`, exécuter `uv run python scripts/sync_documents.py data/documents`.
- Comportement d'archive: la resynchronisation est non destructive; les documents absents du corpus sont archivés via `is_active=false` et les `document_id` sont préservés pour les documents inchangés.
- Limite connue: l'extraction des métadonnées reste partielle sur certains PDF; `report_date`, `reference`, `client` et `expert` peuvent rester `null` si le texte source ne les expose pas clairement.

## Architecture Principale

Le système s'articule autour des composants techniques suivants :
* **LLM Agent** : Azure OpenAI GPT-5.4 mini & nano
* **Embeddings** : text-embedding-3-small (1536 dim.)
* **Vector Store** : PostgreSQL 16 + pgvector
* **Agent** : LangGraph (ReAct agent avec outils)
* **Backend API** : FastAPI (Python 3.12)
* **Observabilité** : LangSmith
* **Frontend** : Next.js (À venir)

## État d'avancement du Projet

### ✅ Ce qui a été fait (MVP Backend Validé)
Le cœur de l'application (backend) est fonctionnel et validé par 78 tests unitaires/E2E.
- **Fondations** : Base de données configurée (PostgreSQL 16, pgvector), modèles SQLAlchemy (cibles : documents, chunks parent/enfant, conversations).
- **Pipeline d'Ingestion** : Loader (PDF PyMuPDF/Docling), chunking parent/child (optimise le contexte vs. match exact), extraction LLM de métadonnées, embedder Azure.
- **RAG Hybride** : Recherche couplée lexical/sémantique (pgvector + tsvector) unifiée via Reciprocal Rank Fusion (RRF).
- **Core Agent (LangGraph)** : Agent ReAct robuste équipé de 5 outils (rechercher, filtrer, résumer, comparer, clarifier).
- **API & Observabilité** : Endpoints FastAPI prêts (SSE streaming pour la réponse du chat), et logging LangSmith pour tracker les appels de l'agent.

### ⏳ Ce qu'il reste à faire
- **Tests Live Data** : Ingestions de vrais rapports PDF d'expertise pour tester la qualité des réponses et la connectivité Azure en conditions réelles.
- **Frontend** : Développement de l'interface utilisateur en Next.js (Chat, streaming, sources cliquables, feedback).
- **Recette finale & Déploiement** : Évaluation formelle des performances de l'agent (RAGAS) et déploiement cloud (VPS) avec infrastructure Docker de production.

## Plan d'implémentation détaillé (Rappel)

**Phase 1 : Planification** ✅
Architecture (LangGraph / Azure OpenAI), et stack définis.

**Phase 2 : Fondations** ✅
Docker Compose, Skeleton FastAPI, Base de données.

**Phase 3 : Pipeline d'ingestion** ✅
Loading, Parsing ciblé, Chunking intelligent, Métadonnées auto-extraites.

**Phase 4 : Agent Agentic RAG** ✅
Modélisation de l'état LangGraph, outils Agent, requêtes de recherche hybrides, système de citations.

**Phase 5 : API & Observabilité** ✅
API complète (chat SSE, documents API), intégration metrics & logs.

**Phase 6 : Frontend** ⏳ *(En attente)*
- Next.js Chat app.
- Interface des citations et panel d'historique.

**Phase 7 : Vérification & Déploiement** ⏳ *(Unit tests ✅, End-to-end ⏳)*
- Test de bout en bout sur LLM avec des données clients.
- Docker production et doc de déploiement.
