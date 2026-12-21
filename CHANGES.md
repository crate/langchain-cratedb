# LangChain CrateDB Adapter Changelog

## Unreleased
- Vector store: Raise a clear error when the embedding size exceeds
  CrateDB's `FLOAT_VECTOR` limit of 2048.

## v0.3.0 - 2026-12-18
- Verified support for Python 3.14
- Fixed failing tests due to changes in langchain
- Dropped support for Python 3.10
- Raised the minimum to sqlalchemy-cratedb 0.43.1 and removed the
  import-time patch of its dialect
- Widened the langchain requirement to allow langchain 1.4 up to 1.7
- Removed `CrateDBRetriever`, a stub that raised `NotImplementedError` when
  created. Use `CrateDBVectorStore.as_retriever()` instead

## v0.2.0 - 2025-12-12
- Updated to langchain 1.x
- Updated to langchain-postgres 0.0.16

## v0.1.1 - 2025-02-05
- Updated to langchain-postgres 0.0.13

## v0.1.0 - 2025-01-03
- Added implementation and software tests for `CrateDBCache`,
  deriving from `SQLAlchemyCache`, and `CrateDBSemanticCache`,
  building upon `CrateDBVectorStore`.

## v0.0.0 - 2024-12-16
- Make it work
- Added implementations for `CrateDBVectorStore`, `CrateDBVectorStoreMultiCollection`,
  `CrateDBChatMessageHistory`, and `CrateDBLoader`.
