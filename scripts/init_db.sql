-- ============================================
-- Enterprise RAG Q&A System - MySQL Schema
-- ============================================
-- This script runs automatically on first MySQL container startup.

-- Create database if not exists (useful for non-Docker setups)
-- CREATE DATABASE IF NOT EXISTS rag_qa CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
-- USE rag_qa;

-- --------------------------------------------
-- Table: qa_pairs
-- Standardized Q&A pairs for structured lookup
-- --------------------------------------------
CREATE TABLE IF NOT EXISTS qa_pairs (
    id              BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
    question        TEXT            NOT NULL                                COMMENT 'The standard question text',
    answer          TEXT            NOT NULL                                COMMENT 'The standard answer text',
    category        VARCHAR(32)     NOT NULL DEFAULT 'general'              COMMENT 'Category: general or professional',
    tags            JSON            NULL                                    COMMENT 'Tags e.g. ["hr", "benefits"]',
    priority        TINYINT         NOT NULL DEFAULT 0                      COMMENT '0=normal, 1=high-frequency (Redis cached)',
    source_doc_id   BIGINT UNSIGNED NULL                                    COMMENT 'FK to documents if sourced from ingested doc',
    is_active       BOOLEAN         NOT NULL DEFAULT TRUE                   COMMENT 'Soft delete flag',
    created_at      DATETIME        NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at      DATETIME        NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,

    INDEX idx_category (category),
    INDEX idx_priority (priority),
    INDEX idx_active (is_active),
    INDEX idx_active_priority (is_active, priority),
    FULLTEXT INDEX ft_question (question)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- --------------------------------------------
-- Table: documents
-- Uploaded document metadata and extracted text
-- --------------------------------------------
CREATE TABLE IF NOT EXISTS documents (
    id              BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
    title           VARCHAR(512)    NOT NULL                                COMMENT 'Document title',
    source          VARCHAR(512)    NULL                                    COMMENT 'Original file path or URL',
    file_type       VARCHAR(32)     NOT NULL                                COMMENT 'File type: pdf, docx, txt, md',
    raw_content     LONGTEXT        NULL                                    COMMENT 'Extracted full text content',
    chunk_count     INT UNSIGNED    NOT NULL DEFAULT 0                      COMMENT 'Number of chunks created',
    status          VARCHAR(32)     NOT NULL DEFAULT 'pending'              COMMENT 'Ingestion status: pending/parsed/chunked/embedded/indexed/failed',
    metadata        JSON            NULL                                    COMMENT 'Custom metadata JSON',
    created_at      DATETIME        NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at      DATETIME        NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,

    INDEX idx_status (status),
    INDEX idx_file_type (file_type),
    INDEX idx_created (created_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- --------------------------------------------
-- Table: document_chunks
-- Individual text chunks from documents
-- --------------------------------------------
CREATE TABLE IF NOT EXISTS document_chunks (
    id              BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
    document_id     BIGINT UNSIGNED NOT NULL                                COMMENT 'FK to documents.id',
    chunk_index     INT UNSIGNED    NOT NULL                                COMMENT 'Position within source document',
    content         TEXT            NOT NULL                                COMMENT 'Chunk text content',
    token_count     INT UNSIGNED    NOT NULL DEFAULT 0                      COMMENT 'Estimated token count',
    chunk_hash      CHAR(64)        NOT NULL                                COMMENT 'SHA-256 hash for deduplication',
    created_at      DATETIME        NOT NULL DEFAULT CURRENT_TIMESTAMP,

    UNIQUE KEY uq_doc_chunk (document_id, chunk_index),
    INDEX idx_hash (chunk_hash),
    CONSTRAINT fk_chunk_doc FOREIGN KEY (document_id)
        REFERENCES documents(id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- --------------------------------------------
-- Table: query_logs
-- Audit log of every Q&A query processed
-- --------------------------------------------
CREATE TABLE IF NOT EXISTS query_logs (
    id              BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
    session_id      VARCHAR(64)     NULL                                    COMMENT 'Session identifier',
    question        TEXT            NOT NULL                                COMMENT 'User question text',
    question_type   VARCHAR(32)     NOT NULL                                COMMENT 'Classification: general or professional',
    route           VARCHAR(32)     NOT NULL                                COMMENT 'Route used: redis/mysql/milvus/llm_direct',
    found_in        VARCHAR(32)     NULL                                    COMMENT 'Which DB had the answer',
    answer          TEXT            NULL                                    COMMENT 'Generated answer text',
    confidence      DECIMAL(5,4)    NULL                                    COMMENT 'Classifier confidence score',
    llm_model       VARCHAR(64)     NULL                                    COMMENT 'LLM model identifier',
    prompt_tokens   INT UNSIGNED    NULL                                    COMMENT 'Prompt token count',
    completion_tokens INT UNSIGNED  NULL                                    COMMENT 'Completion token count',
    response_time_ms INT UNSIGNED   NOT NULL                                COMMENT 'Total response time in ms',
    is_satisfied    BOOLEAN         NULL                                    COMMENT 'User satisfaction (NULL=not rated)',
    created_at      DATETIME        NOT NULL DEFAULT CURRENT_TIMESTAMP,

    INDEX idx_type (question_type),
    INDEX idx_route (route),
    INDEX idx_created (created_at),
    INDEX idx_satisfied (is_satisfied),
    INDEX idx_session (session_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- --------------------------------------------
-- Table: feedback
-- User ratings and corrections for answers
-- --------------------------------------------
CREATE TABLE IF NOT EXISTS feedback (
    id              BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
    query_log_id    BIGINT UNSIGNED NOT NULL                                COMMENT 'FK to query_logs.id',
    rating          TINYINT         NOT NULL                                COMMENT 'Rating on 1-5 scale',
    comment         TEXT            NULL                                    COMMENT 'Free-text feedback',
    corrected_answer TEXT           NULL                                    COMMENT 'Admin-provided correction',
    created_at      DATETIME        NOT NULL DEFAULT CURRENT_TIMESTAMP,

    INDEX idx_query_log (query_log_id),
    CONSTRAINT fk_feedback_log FOREIGN KEY (query_log_id)
        REFERENCES query_logs(id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
