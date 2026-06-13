"""
MySQL Retriever — structured Q&A lookup from the standard knowledge base.

Search strategy:
  1. Full-text search on the qa_pairs.question column (MATCH ... AGAINST)
  2. Fallback: LIKE-based search if fulltext returns no results
  3. Results ranked by relevance + priority (high-freq questions first)
"""

from dataclasses import dataclass
from typing import List, Optional

from sqlalchemy import and_, func, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.logging import get_logger
from app.db.mysql import get_session_ctx
from app.models.sql.qa_pair import QAPair

logger = get_logger(__name__)

# Maximum results to return from MySQL search
MAX_MYSQL_RESULTS = 5


@dataclass
class MySQLLookupResult:
    """Result of a MySQL Q&A lookup."""
    found: bool
    question: str
    answer: Optional[str]
    category: Optional[str]
    qa_id: Optional[int]
    relevance_score: float
    route: str = "mysql"


class MySQLRetriever:
    """MySQL standard Q&A database retriever."""

    def __init__(self):
        pass

    async def lookup(
        self,
        question: str,
        category: str | None = None,
        session: Optional[AsyncSession] = None,
    ) -> MySQLLookupResult:
        """Search for a matching Q&A pair in MySQL.

        Args:
            question: The user's question text.
            category: Optional category filter ('general' or 'professional').
            session: Optional async session. If None, creates a new one.

        Returns:
            MySQLLookupResult with answer if found.
        """
        if session:
            return await self._do_lookup(question, category, session)
        else:
            async with get_session_ctx() as session:
                return await self._do_lookup(question, category, session)

    async def _do_lookup(
        self,
        question: str,
        category: str | None,
        session: AsyncSession,
    ) -> MySQLLookupResult:
        """Internal lookup implementation."""
        # Build base query — only active Q&A pairs
        conditions = [QAPair.is_active == True]

        if category:
            conditions.append(QAPair.category == category)

        # Try full-text search first
        result = await self._fulltext_search(session, question, conditions)
        if result.found:
            return result

        # Fallback: LIKE-based search
        result = await self._like_search(session, question, conditions)
        if result.found:
            return result

        return MySQLLookupResult(
            found=False,
            question=question,
            answer=None,
            category=None,
            qa_id=None,
            relevance_score=0.0,
        )

    async def _fulltext_search(
        self,
        session: AsyncSession,
        question: str,
        conditions: list,
    ) -> MySQLLookupResult:
        """MySQL full-text search on the qa_pairs table."""
        try:
            # MATCH ... AGAINST in boolean mode
            relevance = func.match(QAPair.question).against(text(question))

            query = (
                select(QAPair, relevance.label("score"))
                .where(and_(*conditions))
                .where(
                    func.match(QAPair.question).against(
                        text(f"'{question}' IN BOOLEAN MODE")
                    )
                )
                .order_by(QAPair.priority.desc(), relevance.desc())
                .limit(MAX_MYSQL_RESULTS)
            )

            result = await session.execute(query)
            rows = result.all()

            if rows:
                best = rows[0]
                qa: QAPair = best[0]
                score: float = float(best[1]) if best[1] else 1.0

                logger.debug("MySQL fulltext hit", qa_id=qa.id, score=score)
                return MySQLLookupResult(
                    found=True,
                    question=qa.question,
                    answer=qa.answer,
                    category=qa.category,
                    qa_id=qa.id,
                    relevance_score=score,
                )

        except Exception as e:
            logger.warning("MySQL fulltext search failed, falling back to LIKE", error=str(e))

        return MySQLLookupResult(
            found=False, question=question, answer=None, category=None, qa_id=None,
            relevance_score=0.0,
        )

    async def _like_search(
        self,
        session: AsyncSession,
        question: str,
        conditions: list,
    ) -> MySQLLookupResult:
        """LIKE-based search as fallback when fulltext fails."""
        # Build LIKE pattern from question keywords
        keywords = question.strip().split()
        if not keywords:
            return MySQLLookupResult(
                found=False, question=question, answer=None, category=None, qa_id=None,
                relevance_score=0.0,
            )

        # Use first meaningful keyword for fast filtering
        main_keyword = keywords[0] if len(keywords[0]) >= 2 else (keywords[1] if len(keywords) > 1 else keywords[0])

        query = (
            select(QAPair)
            .where(and_(*conditions))
            .where(QAPair.question.like(f"%{main_keyword}%"))
            .order_by(QAPair.priority.desc())
            .limit(MAX_MYSQL_RESULTS)
        )

        result = await session.execute(query)
        rows = result.scalars().all()

        if rows:
            # Simple keyword match scoring
            best = rows[0]
            q_lower = question.lower()
            a_lower = best.question.lower()

            # Count keyword matches
            matches = sum(1 for kw in keywords if kw.lower() in a_lower)
            score = matches / len(keywords) if keywords else 0

            logger.debug("MySQL LIKE hit", qa_id=best.id, score=score)
            return MySQLLookupResult(
                found=True,
                question=best.question,
                answer=best.answer,
                category=best.category,
                qa_id=best.id,
                relevance_score=score,
            )

        return MySQLLookupResult(
            found=False, question=question, answer=None, category=None, qa_id=None,
            relevance_score=0.0,
        )

    async def get_active_qa_pairs(
        self,
        category: str | None = None,
        priority: int | None = None,
        limit: int = 100,
    ) -> List[QAPair]:
        """Get active Q&A pairs for admin/sync purposes.

        Args:
            category: Optional category filter.
            priority: Optional priority filter (0 or 1).
            limit: Maximum results.

        Returns:
            List of QAPair ORM objects.
        """
        async with get_session_ctx() as session:
            conditions = [QAPair.is_active == True]
            if category:
                conditions.append(QAPair.category == category)
            if priority is not None:
                conditions.append(QAPair.priority == priority)

            query = (
                select(QAPair)
                .where(and_(*conditions))
                .order_by(QAPair.priority.desc(), QAPair.created_at.desc())
                .limit(limit)
            )
            result = await session.execute(query)
            return list(result.scalars().all())


# --- Module-level convenience ---

_global_mysql_retriever: Optional[MySQLRetriever] = None


def get_mysql_retriever() -> MySQLRetriever:
    """Get or create the global MySQL retriever instance."""
    global _global_mysql_retriever
    if _global_mysql_retriever is None:
        _global_mysql_retriever = MySQLRetriever()
    return _global_mysql_retriever
