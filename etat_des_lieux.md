# État des Lieux : Réalisations vs Prévisions

Ce document expose l'avancement actuel du projet Agentic RAG en le comparant avec la feuille de route initiale.

## 1. Ce qui est déjà développé ✅

### Backend (Cœur SQL & RAG)
- **Ingestion Hybride** : Pipeline complet de traitement PDF (Chunking, Embedding Azure, RRF Search).
- **Agent LangGraph** : Boucle de réflexion ReAct opérationnelle avec outils de recherche et de filtrage.
- **Persistence** : Historisation complète des conversations et messages dans PostgreSQL.
- **Sync CLI** : Script [sync_documents.py](file:///home/lucas_allard/projets/agentic-rag/backend/scripts/sync_documents.py) pour synchroniser automatiquement le dossier local avec la DB.

### Frontend (Interface Expert)
- **Chat Streaming** : Interface temps réel via SSE.
- **Citations Interactives** : Badges sources cliquables avec parsing markdown.
- **Sidebar Dynamique** : Navigation entre sessions avec titres auto-générés.
- **Design System** : Thème premium utilisant Tailwind v4 et shadcn/ui.

## 2. Ce qui est en attente / Non fait 🚧

### Fonctionnalités prévues mais non finalisées
- **Visionneuse PDF Native** : Le panneau latéral d'inspection est prêt, mais il affiche actuellement l'extrait textuel brut au lieu du PDF original incrusté.
- **Outils Spécialisés** : Les outils [get_document_summary](file:///home/lucas_allard/projets/agentic-rag/backend/app/agent/tools.py#114-131) et [compare_documents](file:///home/lucas_allard/projets/agentic-rag/backend/app/agent/tools.py#133-151) sont des "stubs" (coquilles vides) qui attendent encore leur logique métier.

### Phases Planifiées (Task List)
- **Phase d'Évaluation (Ragas)** : Mise en place de tests quantitatifs pour mesurer la précision des réponses.

## 3. Recommandations de Développement (Gap Analysis) 🚀

| Priorité | Recommandation | Bénéfice attendu |
| :--- | :--- | :--- |
| **Haute** | **Reranking (BGE)** | Augmenter radicalement la précision en triant les documents avant lecture. |
| **Moyenne** | **Extraction Techniques** | Création d'un outil dédié pour extraire des tables de chiffres proprement. |
| **Moyenne** | **PDF Viewer** | Finaliser l'affichage du PDF réel pour une confiance totale de l'expert. |
| **Basse** | **Auto-Critique** | Ajouter une étape de vérification interne de l'agent pour limiter les hallucinations. |

---
*Bilan : Le socle architectural est terminé à 100%. Le projet est prêt pour l'intégration de fonctionnalités métier avancées.*
