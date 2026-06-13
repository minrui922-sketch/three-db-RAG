"""
Prompt templates for LLM answer generation.

Uses Jinja2-style templates with simple string formatting for dependency-free operation.
"""

from typing import List

from app.services.reranker.bge_reranker import ChunkResult


def build_rag_prompt(
    question: str,
    chunks: List[ChunkResult],
    system_prompt: str | None = None,
) -> str:
    """Build a RAG prompt with context chunks for professional business questions.

    Args:
        question: The user's question.
        chunks: Re-ranked context chunks (top_k after rerank).
        system_prompt: Optional system-level instruction.

    Returns:
        Formatted prompt string with context and question.
    """
    # Build context from chunks
    context_parts = []
    for i, chunk in enumerate(chunks, 1):
        source_info = f"[来源: {chunk.source}]" if chunk.source else "[来源: 未知文档]"
        context_parts.append(f"{source_info}\n{chunk.chunk_text}")

    context_text = "\n\n---\n\n".join(context_parts)

    prompt = f"""你是一个企业内部问答助手。请**仅基于**以下提供的上下文信息来回答问题。

如果上下文信息不足以完整回答问题，请明确说明哪些信息缺失，不要编造答案。
引用具体文档时，请注明来源。

## 上下文信息

{context_text}

## 用户问题

{question}

## 回答要求

- 基于上下文信息作答，不要使用外部知识
- 如果上下文不完整，明确指出缺失的信息
- 引用来源时使用 [来源: xxx] 格式
- 保持回答清晰、准确、可操作

## 回答"""
    return prompt


def build_direct_prompt(
    question: str,
    system_prompt: str | None = None,
) -> str:
    """Build a direct prompt for general daily questions (no RAG context).

    Args:
        question: The user's question.
        system_prompt: Optional system-level instruction.

    Returns:
        Formatted prompt string.
    """
    prompt = f"""你是一个友好的企业内部助手，帮助员工解答日常办公问题。

请简洁、直接地回答以下问题。答案应当实用、礼貌、易于理解。

## 用户问题

{question}

## 回答"""
    return prompt


def build_system_prompt() -> str:
    """Get the default system prompt for the LLM."""
    from app.core.config import get_settings

    return get_settings().llm.system_prompt
