# LangChain CrateDB Adapter Changelog

## Unreleased
- Raised the minimum to sqlalchemy-cratedb 0.43.1 and removed the
  import-time patch of its dialect
- Updated to langchain 1.6 and langchain-postgres 0.0.19
- Deprecated the `connection_string` argument of `CrateDBChatMessageHistory`.
  Use `connection` instead
- Fixed `CrateDBChatMessageHistory` with current langchain-community
- Removed `CrateDBRetriever`, a stub that raised `NotImplementedError` when
  created. Use `CrateDBVectorStore.as_retriever()` instead

## v0.2.1 - 2026-06-19
- Verified support for Python 3.14
- Fixed failing tests due to changes in langchain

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
