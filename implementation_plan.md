# Plan d'implémentation final — Agentic RAG V1 · Zuhiatz Solutions

## Contexte

Assistant IA (Agentic RAG) pour un cabinet d'expertise industrielle (10-12 personnes). L'agent interroge des centaines de rapports d'expertise (PDF textuels) et fournit des réponses sourcées et traçables.

### Décisions validées

| Aspect | Choix |
|---|---|
| **LLM Agent** | Azure OpenAI GPT-5.4 mini |
| **LLM Grading / Routing** | Azure OpenAI GPT-5.4 nano |
| **Embeddings** | text-embedding-3-small (1536 dim.) |
| **Vector Store** | PostgreSQL 16 + pgvector |
| **OCR** | PyMuPDF (rapide) + Docling (fallback scans) |
| **Agent** | LangGraph — ReAct agent avec outils |
| **Observabilité** | LangSmith (plan gratuit, 5K traces/mois) |
| **Backend** | Python 3.12 + FastAPI |
| **Frontend** | Next.js |
| **Hébergement** | VPS OVH/Hetzner (~15-20€/mois, min 4 Go RAM) |
| **Cache sémantique** | Reporté en V1.1 |

---

## Architecture globale

```mermaid
graph TB
    subgraph "Frontend — Next.js"
        UI["Interface Chat"]
    end

    subgraph "API — FastAPI"
        API["Endpoints REST"]
        SSE["Streaming SSE"]
    end

    subgraph "Agent — LangGraph ReAct"
        AGENT["🧠 Agent Node\n(GPT-5.4 mini)"]
        TOOLS["🔧 Tool Node"]
        CITE["📎 Citation Node"]
        FALLBACK["⚠️ Fallback Node"]
    end

    subgraph "Outils de l'agent"
        T1["search_documents"]
        T2["filter_by_metadata"]
        T3["get_document_summary"]
        T4["compare_documents"]
        T5["ask_user_clarification"]
    end

    subgraph "Retrieval"
        HYBRID["Hybrid Search\n(pgvector + tsvector)"]
        RRF["RRF Fusion"]
    end

    subgraph "Ingestion"
        LOADER["PDF Loader"]
        PARSER["PyMuPDF / Docling"]
        CHUNKER["Parent-Child Chunker"]
        META["Metadata Extractor\n(GPT-5.4 nano)"]
        EMB["Embedder\n(text-embedding-3-small)"]
    end

    subgraph "PostgreSQL + pgvector"
        DB["Métadonnées\nConversations\nFeedback"]
        VS["Embeddings vectoriels"]
        FTS["Full-text (tsvector)"]
    end

    subgraph "Observabilité"
        LS["LangSmith\n(Traces agent)"]
        LOGS["Logs structurés"]
    end

    UI --> API --> AGENT
    AGENT -->|"Appel outil"| TOOLS --> AGENT
    AGENT -->|"Réponse"| CITE --> SSE --> UI
    AGENT -->|"Max étapes"| FALLBACK --> SSE

    TOOLS --> T1 & T2 & T3 & T4 & T5
    T1 & T2 --> HYBRID --> RRF --> AGENT

    LOADER --> PARSER --> CHUNKER --> META --> EMB --> VS
    META --> DB
    AGENT --> LS
```

---

## Stratégie multi-modèles Azure OpenAI

| Tâche | Modèle | Prix output ($/M) | Justification |
|---|---|---|---|
| 🧠 Raisonnement agent (ReAct) | **GPT-5.4 mini** | $4.50 | Meilleur rapport perf/coût agentic |
| 📊 Grading pertinence | **GPT-5.4 nano** | $1.25 | Classification binaire, ultra-rapide |
| 🔄 Query rewriting | **GPT-5.4 nano** | $1.25 | Tâche simple de réécriture |
| 📝 Génération finale | **GPT-5.4 mini** | $4.50 | Qualité + citations précises |
| 📑 Résumé / Comparaison | **GPT-5.4 mini** | $4.50 | Raisonnement complexe |
| 🏷️ Extraction métadonnées (ingestion) | **GPT-5.4 nano** | $1.25 | ~$0.001/document |
| 📐 Embeddings | **text-embedding-3-small** | $0.02 | 1536 dim., suffisant RAG FR |

**Coût estimé** : ~$30-150/mois pour 50-100 questions/jour.

---

## Arborescence du projet

```
agentic-rag/
├── docker-compose.yml
├── .env.example
├── README.md
├── backend/
│   ├── pyproject.toml
│   ├── Dockerfile
│   ├── alembic/
│   │   └── versions/
│   ├── app/
│   │   ├── main.py
│   │   ├── config.py
│   │   ├── models/
│   │   │   ├── document.py       # Document + métadonnées
│   │   │   ├── chunk.py          # Parent chunks + child chunks
│   │   │   ├── conversation.py   # Historique + mémoire
│   │   │   └── feedback.py       # 👍/👎 utilisateur
│   │   ├── ingestion/
│   │   │   ├── loader.py         # PDF loader + détection type
│   │   │   ├── parser.py         # PyMuPDF + Docling fallback
│   │   │   ├── chunker.py        # Parent-child chunking
│   │   │   ├── metadata.py       # Extraction LLM métadonnées
│   │   │   └── embedder.py       # Batch embedding + pgvector
│   │   ├── agent/
│   │   │   ├── graph.py          # Graphe LangGraph ReAct
│   │   │   ├── state.py          # État agent + mémoire
│   │   │   ├── tools.py          # 5 outils de l'agent
│   │   │   ├── prompts.py        # Prompt système expert
│   │   │   └── guardrails.py     # Limites et protections
│   │   ├── retrieval/
│   │   │   └── hybrid_search.py  # Sémantique + full-text + RRF
│   │   ├── api/
│   │   │   ├── chat.py           # POST /api/chat (SSE)
│   │   │   ├── documents.py      # Ingestion + listing
│   │   │   └── conversations.py  # Historique
│   │   └── services/
│   │       ├── azure_openai.py   # Client avec retry + rate limit
│   │       └── citation.py       # Moteur de citations
│   └── tests/
│       ├── test_ingestion.py
│       ├── test_agent.py
│       ├── test_retrieval.py
│       └── test_tools.py
└── frontend/
    ├── package.json
    ├── Dockerfile
    └── src/
```

---

## Composants détaillés

### 1. Fondations

#### [NEW] docker-compose.yml
- PostgreSQL 16 + pgvector (extension), volume persistant
- Backend FastAPI, Frontend Next.js
- Backup automatique pg_dump quotidien (cron vers stockage externe)

#### [NEW] .env.example
- Azure OpenAI : endpoint, clé, déploiements (mini, nano, embedding)
- LangSmith : API key, project name
- PostgreSQL DSN
- Config app (max_steps, chunk_sizes, etc.)

#### [NEW] backend/pyproject.toml
- Core : `fastapi`, `uvicorn`, `sqlalchemy`, `asyncpg`, `pgvector`
- Agent : `langchain`, `langgraph`, `langchain-openai`, `langsmith`
- Ingestion : `pymupdf`, `docling`
- DB : `alembic`
- Tests : `pytest`, `httpx`, `ragas`

---

### 2. Ingestion

#### [NEW] loader.py
- Chargement PDF depuis répertoire local
- Détection textuel vs scanné (heuristique : ratio texte extractible / nb pages)

#### [NEW] parser.py
- **Chemin rapide** : PyMuPDF pour PDF textuels (quasi-instantané)
- **Chemin fallback** : Docling pour scans (OCR + structure sémantique)
- Sortie unifiée : texte + structure (titres, sections, tableaux)
- Gestion erreurs : PDF corrompus → log + skip avec notification

#### [NEW] chunker.py — Parent-Child Chunking

```
Document
├── Parent Chunk 1 (~1500 tokens, overlap 200)
│   ├── Child Chunk 1.1 (~300 tokens)
│   ├── Child Chunk 1.2 (~300 tokens)
│   └── Child Chunk 1.3 (~300 tokens)
├── Parent Chunk 2
│   ├── Child Chunk 2.1
│   └── ...
```

- **Child chunks** : petits (~300 tokens) → indexés dans pgvector pour la précision du retrieval
- **Parent chunks** : plus gros (~1500 tokens) → envoyés au LLM pour le contexte complet
- On recherche sur les children, on envoie le parent correspondant
- Chaque chunk conserve : source, page, section, position, parent_id

#### [NEW] metadata.py — Extraction structurée

Extraction automatique via GPT-5.4 nano sur la première page de chaque document :

| Métadonnée | Méthode |
|---|---|
| Référence dossier | Regex + LLM |
| Date du rapport | LLM |
| Client / Assuré | LLM |
| Type de sinistre | LLM (classification) |
| Machine / Équipement | LLM |
| Expert rédacteur | Regex + LLM |

> [!NOTE]
> Ce schéma de métadonnées est **extensible**. D'autres champs pourront être ajoutés après consultation avec les experts Zuhiatz, sans modification d'architecture (stockage JSONB en PostgreSQL).

#### [NEW] embedder.py
- Batch embedding via Azure OpenAI `text-embedding-3-small`
- Insertion des child chunks dans pgvector (`vector(1536)`)
- Index HNSW pour la recherche rapide

---

### 3. Agent Agentic RAG (cœur du système)

#### [NEW] state.py

```python
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]  # Historique + raisonnement
    documents: list[RetrievedDocument]       # Documents récupérés
    citations: list[Citation]                # Sources utilisées
    step_count: int                          # Compteur (max 6)
    conversation_id: str                     # ID conversation
```

#### [NEW] tools.py — 5 outils

| Outil | Description |
|---|---|
| `search_documents(query, top_k)` | Recherche hybride dans les archives |
| `filter_by_metadata(filters)` | Filtrage par date, client, type, machine |
| `get_document_summary(doc_id)` | Résumé d'un document complet |
| `compare_documents(doc_ids)` | Comparaison croisée |
| `ask_user_clarification(question)` | Demande de précision |

#### [NEW] graph.py — Graphe LangGraph ReAct

```mermaid
graph TD
    START["Message"] --> AGENT["🧠 Agent\n(GPT-5.4 mini)"]
    AGENT -->|"Tool call"| TOOLS["🔧 Tools"]
    TOOLS --> AGENT
    AGENT -->|"Réponse"| CITE["📎 Citations"]
    CITE --> END["Réponse finale"]
    AGENT -->|"step >= 6"| FALLBACK["⚠️ Fallback"]
    FALLBACK --> END
```

Boucle Agent ↔ Tools jusqu'à ce que l'agent décide de répondre ou atteigne la limite.

#### [NEW] prompts.py
- Prompt système spécialisé expertise industrielle
- Instructions anti-hallucination strictes
- Consignes de citation obligatoire
- Glossaire technique extensible

#### [NEW] guardrails.py
- Max 6 étapes par question
- Détection questions hors périmètre
- Limite de tokens par appel (truncation contexte)
- Validation des tool calls avant exécution

---

### 4. Mémoire conversationnelle

- **Court terme** : les derniers N messages dans `AgentState.messages` (LangGraph natif)
- **Fenêtre glissante** : au-delà de 10 messages, résumé automatique des échanges anciens (GPT-5.4 nano)
- **Persistance** : conversations sauvegardées en PostgreSQL, reprise possible

---

### 5. Recherche hybride

#### [NEW] hybrid_search.py
- **Sémantique** : pgvector, distance cosinus sur child chunks
- **Lexicale** : `tsvector` PostgreSQL avec config française (`french` dictionary)
- **Fusion** : Reciprocal Rank Fusion (RRF) sur les deux listes
- **Filtrage** : par métadonnées (date, client, type, machine) via WHERE SQL
- **Expansion** : quand un child chunk matche, on récupère le parent chunk
- Top-K configurable (défaut : 8 children → parents correspondants)

---

### 6. Service Azure OpenAI

#### [NEW] azure_openai.py
- Client wrapper avec :
  - **Retry** avec exponential backoff (erreurs 429, 500, 503)
  - **Rate limiting** côté client (semaphore, max concurrence)
  - **Compteur de tokens** par requête et par conversation
  - **Timeout** configurable par type d'appel
  - **Fallback** : si Azure est down → message « service temporairement indisponible »

---

### 7. Observabilité (LangSmith)

- Intégration native LangGraph → LangSmith
- Chaque run d'agent tracé : question, outils appelés, documents récupérés, réponse
- Métriques automatiques : latence, tokens utilisés, nombre d'étapes
- Dashboard pour analyser les patterns d'utilisation et détecter les régressions

---

### 8. API FastAPI

#### [NEW] chat.py
- `POST /api/chat` : streaming SSE, invocation agent LangGraph
- Gère le contexte conversationnel (conversation_id)

#### [NEW] documents.py
- `POST /api/documents/ingest` : ingestion d'un répertoire
- `GET /api/documents` : liste avec métadonnées
- `GET /api/documents/{id}` : détail

#### [NEW] conversations.py
- `GET /api/conversations` : historique
- `GET /api/conversations/{id}` : messages d'une conversation

---

### 9. Frontend Next.js

- Interface chat premium avec design professionnel
- Streaming SSE des réponses en temps réel
- Cartes de sources cliquables (document, page, section)
- Sidebar : historique des conversations
- Boutons feedback 👍/👎 sur chaque réponse
- Mode sombre par défaut
- Responsive (tablette pour usage terrain)

---

### 10. Évaluation (RAGAS)

- Jeu de test de 20-30 questions avec réponses attendues (à construire avec Zuhiatz)
- Métriques : Faithfulness, Answer Relevancy, Context Precision, Context Recall
- Exécution avant chaque mise en production pour détecter les régressions
- Stockage des résultats pour suivi des améliorations

---

## Roadmap V1.1+

| Fonctionnalité | Version |
|---|---|
| Cache sémantique | V1.1 |
| Intégration Nextcloud | V1.2 |
| Analytics / Dashboard utilisation | V1.2 |
| Gestion droits d'accès (RBAC) | V1.3 |
| Upload documents via interface | V1.3 |
| Guard-rails avancés (injection prompt) | V1.3 |
| Versioning documents (re-indexation incrémentale) | V2.0 |

---

## Plan de vérification

### Tests automatisés

```bash
cd backend && python -m pytest tests/ -v
```

1. **test_ingestion.py** : chunker parent-child, extraction métadonnées, parsing PDF
2. **test_tools.py** : chaque outil individuellement (search, filter, summarize, compare)
3. **test_agent.py** : scénarios E2E avec LLM mocké (simple, complexe, ambiguë)
4. **test_retrieval.py** : recherche hybride, RRF, expansion parent-child

### Évaluation RAGAS

```bash
cd backend && python -m pytest tests/test_evaluation.py -v
```
- 20-30 questions/réponses pré-définies
- Seuils minimaux : Faithfulness > 0.8, Relevancy > 0.7

### Vérification manuelle

5. **Test avec documents réels** (5-10 rapports Zuhiatz) :
   - Question factuelle simple
   - Question de résumé
   - Question comparative multi-documents
   - Question ambiguë → demande de clarification
   - Question hors périmètre → refus poli
   - Conversation multi-tours (contexte)

6. **Test de résilience** :
   - Coupure Azure OpenAI → message « service indisponible »
   - PDF corrompu → log + skip
   - Dépassement rate limit → retry transparent

7. **Test interface web** : streaming, sources, historique, feedback 👍/👎
