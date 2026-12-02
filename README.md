# OMNI-CHECK

### Orchestrated Multi-agent Network for Intelligence, Compliance, HR Evaluation, and Control Kernel

OMNI-CHECK is an AI-assisted organizational verification and evaluation
platform that brings two important workflows into one system:

1.  **Compliance and Document Investigation** --- examines uploaded
    documents against policies, extracts evidence, evaluates structured
    rules, identifies contradictions and uncertainty, and produces
    evidence-backed reports.
2.  **HR and Candidate Evaluation** --- supports job-description setup,
    resume review, browser-based interviews, speech interaction,
    transcript-based assessment, and structured candidate evaluation
    reports.

The project is designed as a **decision-support system**. It assists
compliance reviewers and HR teams by organizing information and
generating explainable assessments; it does not replace final human
judgment, make autonomous hiring decisions, or establish legal
compliance by itself.

------------------------------------------------------------------------

## Table of Contents

-   [Project Overview](#project-overview)
-   [Why OMNI-CHECK?](#why-omni-check)
-   [Core Modules](#core-modules)
    -   [Compliance and Document
        Investigation](#1-compliance-and-document-investigation)
    -   [HR and Candidate Evaluation](#2-hr-and-candidate-evaluation)
-   [System Architecture](#system-architecture)
-   [Technology Stack](#technology-stack)
-   [Background Task Processing](#background-task-processing)
-   [AI and LLM Integration](#ai-and-llm-integration)
-   [Voice Interaction](#voice-interaction)
-   [Compliance Evaluation Framework](#compliance-evaluation-framework)
-   [Testing and Validation](#testing-and-validation)
-   [Local Development Setup](#local-development-setup)
-   [Environment Configuration](#environment-configuration)
-   [Security and Responsible Use](#security-and-responsible-use)
-   [Current Scope and Limitations](#current-scope-and-limitations)
-   [Future Enhancements](#future-enhancements)

------------------------------------------------------------------------

## Project Overview

Organizations frequently need to verify documents against internal
policies, investigate evidence across multiple sources, and evaluate
candidates consistently during recruitment. These workflows often
involve lengthy documents, multiple processing stages, manual
comparisons, and large volumes of unstructured information.

OMNI-CHECK brings these capabilities into one modular platform. Its
backend coordinates API requests, background processing, data
persistence, rule evaluation, and AI-assisted analysis. Specialized
services handle the individual stages of the compliance and HR
workflows.

### Project objectives

-   Reduce repetitive manual work in document investigation and
    candidate assessment.
-   Convert unstructured information into structured facts, evidence,
    and evaluation outputs.
-   Keep rule-based checks distinct from language-model-generated
    interpretation.
-   Preserve links between evidence, policies, rules, and conclusions
    wherever supported by the workflow.
-   Provide structured reports that can be reviewed by a human
    decision-maker.
-   Support long-running operations without blocking normal API
    requests.

------------------------------------------------------------------------

## Why OMNI-CHECK?

-   **OMNI** represents the platform's broad scope across organizational
    functions.
-   **CHECK** represents systematic examination, verification, and
    evaluation.

The expanded project name is **Orchestrated Multi-agent Network for
Intelligence, Compliance, HR Evaluation, and Control Kernel**.

In the implementation, *orchestration* refers to coordinating the
workflow stages and services. *Control Kernel* is a conceptual name for
the shared backend coordination foundation; it should not be interpreted
as a separate operating-system kernel or a single dedicated kernel
service.

The platform uses modular services and AI-assisted stages. The term
*multi-agent* describes the specialized, coordinated nature of the
system; it does not imply that every module or processing stage is an
independently autonomous agent.

------------------------------------------------------------------------

## Core Modules

### 1. Compliance and Document Investigation

This module assists with investigating documents and evaluating them
against supplied policies or rulebooks.

#### High-level workflow

1.  **Input** --- the user supplies investigation documents and the
    relevant policy/rulebook, along with an investigation objective.
2.  **Text extraction and normalization** --- document content is
    extracted and prepared for downstream processing.
3.  **Fact and evidence identification** --- relevant statements and
    supporting evidence are identified.
4.  **Policy compilation** --- natural-language policy requirements can
    be interpreted into structured rule representations.
5.  **Validation** --- structured rule data is validated before
    evaluation.
6.  **Rule evaluation** --- deterministic checks evaluate applicable
    structured conditions.
7.  **Evidence linking and reasoning** --- evidence can be linked across
    documents and related to rules and findings.
8.  **Contradiction and uncertainty analysis** --- the workflow checks
    for conflicting information and cases where the available evidence
    is insufficient or uncertain.
9.  **Report generation** --- findings are assembled into a structured,
    evidence-oriented report for human review.

#### Key design principles

-   **Evidence before conclusions:** findings should be supported by
    extracted evidence.
-   **Structured policy evaluation:** natural-language policy
    interpretation is separated from deterministic rule execution.
-   **Three-valued outcomes:** rule evaluation can distinguish `TRUE`,
    `FALSE`, and `UNKNOWN`, rather than forcing every case into a binary
    result.
-   **Traceability:** evidence lineage helps reviewers understand which
    source information supports a finding.
-   **Uncertainty awareness:** missing or conflicting evidence should be
    surfaced instead of silently treated as a confirmed result.

The exact extraction capabilities depend on the document formats and
parsers enabled in the current implementation. OCR should not be assumed
for scanned documents unless an OCR engine is configured in the deployed
version.

### 2. HR and Candidate Evaluation

This module supports an AI-assisted recruitment assessment workflow.

#### High-level workflow

1.  **Job description setup** --- HR provides the role requirements and
    evaluation context.
2.  **Resume submission** --- the candidate's resume is supplied for
    review.
3.  **Interview setup** --- the candidate enters the browser-based
    interview experience.
4.  **Interview interaction** --- interview questions are presented and
    candidate responses are collected.
5.  **Transcript preparation** --- spoken responses can be converted
    into text using browser speech-recognition functionality.
6.  **AI-assisted assessment** --- the backend provides the job
    description, resume, and interview content to the configured LLM
    workflow.
7.  **Structured report** --- the system generates evaluation feedback
    and a structured assessment for HR review.
8.  **Human review** --- HR reviews the evidence and assessment before
    making any recruitment decision.

#### Interview integrity signals

The interview experience may collect contextual browser or session
events, such as full-screen exit or window/tab changes, where enabled.
Such events are **signals for review, not proof of cheating or
misconduct**. They should be interpreted in context and should not
independently determine a candidate's outcome.

#### Human-in-the-loop principle

OMNI-CHECK is intended to assist HR teams. The generated scores,
feedback, and recommendations are decision-support information; the
final hiring decision remains with authorized human reviewers.

------------------------------------------------------------------------

## System Architecture

The application follows a modular backend architecture.

``` text
                         OMNI-CHECK
                              |
                +-------------+-------------+
                |                           |
       Compliance Module              HR Module
                |                           |
       Document processing           Resume processing
       Evidence extraction           Interview workflow
       Policy compilation            Speech / transcript
       Structured rule checks        LLM-assisted assessment
       Contradiction analysis        Structured HR report
                |                           |
                +-------------+-------------+
                              |
                       FastAPI Backend
                              |
             +----------------+----------------+
             |                |                |
        API / Routers    Background Tasks   Data Layer
             |                |                |
        Request and       Celery Worker    PostgreSQL
        validation             |
                               |
                         Redis Broker
                               |
                      Task status / results
```

### Backend coordination responsibilities

  -----------------------------------------------------------------------
  Component                           Responsibility
  ----------------------------------- -----------------------------------
  FastAPI                             Exposes backend endpoints,
                                      validates requests, and coordinates
                                      application services.

  Pydantic                            Validates and structures request
                                      and response data.

  Celery                              Executes long-running tasks in
                                      background workers.

  Redis                               Acts as the message broker through
                                      which background task messages are
                                      queued and consumed.

  PostgreSQL                          Stores persistent application data
                                      and processing results.

  SQLAlchemy                          Provides ORM-based interaction with
                                      relational database models.

  Module services                     Implement the specialized
                                      compliance and HR workflow stages.
  -----------------------------------------------------------------------

The architecture separates request handling from time-consuming
processing so that lengthy document or interview-analysis tasks do not
need to run inside the initial API request.

------------------------------------------------------------------------

## Technology Stack

The following technologies are part of the project context. Exact
versions and optional integrations should be checked against the
repository's dependency and environment files.

  -----------------------------------------------------------------------
  Layer                   Technology              Role
  ----------------------- ----------------------- -----------------------
  Backend API             Python, FastAPI         API endpoints and
                                                  workflow coordination

  Data validation         Pydantic                Schema and input
                                                  validation

  Background processing   Celery                  Asynchronous task
                                                  execution

  Message broker          Redis                   Queues task messages
                                                  for Celery

  Database                PostgreSQL              Persistent relational
                                                  storage

  ORM                     SQLAlchemy              Database interaction

  Local infrastructure    Docker                  Runs Redis in a Linux
                                                  container in the
                                                  Windows development
                                                  setup

  Frontend                HTML, CSS, JavaScript   Browser-based
                                                  application and
                                                  interview interface

  AI inference            Groq API                Hosted inference access
                                                  for supported LLMs

  LLM providers           Groq, Gemini, Ollama    Configurable
                                                  model-provider
                                                  integrations, depending
                                                  on runtime
                                                  configuration

  Browser speech          Web Speech API          Speech recognition and
                                                  speech synthesis in
                                                  supported browsers
  -----------------------------------------------------------------------

### Why FastAPI?

FastAPI was selected because the backend is Python-based and integrates
naturally with the Python AI/document-processing ecosystem. It also
provides request validation through Pydantic, automatic OpenAPI/Swagger
documentation, and a modular way to expose API routes and initiate
background tasks.

### Why Docker for Redis?

In the Windows development environment, Docker was used to run Redis in
a Linux container rather than relying on a native Windows Redis
installation. In this setup, Docker's role is to provide the Redis
runtime. It should not be described as a team collaboration or
shared-workspace tool, and it should not be assumed that the entire
application runs inside Docker.

### Redis and Celery are not interchangeable

-   Redis stores/queues messages for background tasks.
-   Celery workers retrieve those messages and execute the Python task
    functions.
-   PostgreSQL stores durable application records and results.

Redis is the broker in this workflow; it is not the application's
primary relational database.

------------------------------------------------------------------------

## Background Task Processing

Document investigation and candidate assessment can take longer than a
normal API request. OMNI-CHECK uses a background task workflow for such
operations.

``` text
Frontend
   |
   | API request
   v
FastAPI
   |
   | Enqueue task
   v
Redis (broker)
   |
   | Worker retrieves task
   v
Celery Worker
   |
   | Runs module-specific processing
   v
Compliance / HR Services
   |
   +------> PostgreSQL (persistent data/results)
   |
   v
Task result / report
   |
   v
Frontend
```

This design improves responsiveness by allowing the API to acknowledge
or track work while a Celery worker performs the longer processing
stages.

------------------------------------------------------------------------

## AI and LLM Integration

OMNI-CHECK uses large language models for language-oriented tasks such
as interpreting unstructured text, assisting with policy interpretation,
analysing candidate information, and producing structured explanations
or reports.

### Groq and Llama

-   **Groq** is the inference platform/API provider used to run
    supported language models.
-   **Llama 3.3 70B** is a language model developed by Meta.
-   In the HR workflow, the configured Groq model is used to analyse
    candidate-related context and produce structured assessment output.

A model name such as `llama-3.3-70b-versatile` identifies the model
requested from the provider; it is not the name of the Groq platform.

### Other provider integrations

The project context includes Groq, Gemini, and Ollama provider
configurations. Which provider is active depends on the environment
variables and runtime configuration. Do not assume that every provider
is called for every request or that a particular fallback sequence is
active unless the current code/configuration confirms it.

### LLMs and deterministic logic

The system distinguishes between language-model assistance and
deterministic evaluation:

-   LLMs help interpret and analyse natural-language information.
-   Structured schemas validate model outputs and compiled rule data.
-   Deterministic rule logic evaluates structured conditions where
    applicable.
-   Reports combine relevant outputs for human inspection.

LLM-generated content can be incorrect or incomplete. Important findings
should be checked against the source documents and applicable policies.

------------------------------------------------------------------------

## Voice Interaction

The browser-based HR interview interface uses browser speech
capabilities through the **Web Speech API**, where supported by the
browser.

### Speech-to-Text (STT)

The browser's `SpeechRecognition` / `webkitSpeechRecognition` interface
converts the candidate's spoken response into text. The recognized text
is displayed for review and can be edited before submission.

The interview implementation configures Indian English (`en-IN`) and
uses continuous and interim recognition settings where supported.

### Text-to-Speech (TTS)

The browser's `speechSynthesis` interface and `SpeechSynthesisUtterance`
are used to read interview text or AI-generated questions aloud.

### Voice workflow

``` text
AI interview question
        |
        v
Browser Text-to-Speech
        |
        v
Candidate hears question
        |
        v
Candidate speaks into microphone
        |
        v
Browser Speech Recognition
        |
        v
Editable response transcript
        |
        v
WebSocket / backend interview workflow
        |
        v
AI-assisted assessment
```

Speech recognition and synthesis are browser capabilities, not a
custom-trained speech model. Availability and behavior can differ
between browsers and operating systems. A browser may require microphone
permission and an internet connection for its speech-recognition
implementation.

------------------------------------------------------------------------

## Compliance Evaluation Framework

The compliance work has been evaluated through a staged V1--V8
framework. These versions represent **benchmark/workflow
configurations**, not eight separate machine-learning models.

  -----------------------------------------------------------------------
  Version                             Main capability added
  ----------------------------------- -----------------------------------
  V1                                  Legacy free-text baseline

  V2                                  Structured evidence-graph baseline

  V3                                  V2 plus compiled-policy evaluation
                                      path

  V4                                  V3 plus cross-document linking and
                                      reasoning

  V5                                  V4 plus contradiction heuristics

  V6                                  V5 plus self-verification

  V7                                  V6 plus counterfactual reasoning

  V8                                  V7 plus policy-applicability
                                      verification and uncertainty
                                      assessment
  -----------------------------------------------------------------------

Additional evaluation concepts used in the framework include:

-   **Evidence lineage (7A):** tracing findings to supporting source
    evidence.
-   **Self-verification (7B):** an additional verification stage for
    generated analysis.
-   **Policy applicability verification (7C):** checking whether a
    policy/rule applies to the case being evaluated.
-   **Outcome mapping (7D):** mapping evaluated conditions to structured
    outcomes.

A later version adds processing stages; it does not automatically
guarantee higher accuracy. Results should be interpreted using the
benchmark definitions, test data, and evaluation methodology.

------------------------------------------------------------------------

## Testing and Validation

The compliance module's recorded test run completed with:

-   **267 tests passed**
-   **7 tests skipped**
-   **31.41 seconds** reported execution time

These figures describe a recorded test run and should be refreshed by
running the current repository test suite before using them as a claim
about the latest commit.

Run the test command documented by the repository. If the project uses
pytest and the test dependencies are installed, the usual command is:

``` bash
pytest
```

Passing tests indicate that the covered test cases passed; they do not
prove that every real-world document, policy, browser, or candidate
scenario will behave correctly.

------------------------------------------------------------------------

## Local Development Setup

> **Note:** The exact commands, package manager, entry-point module,
> frontend start command, and required environment-variable names must
> be taken from the current repository. The outline below describes the
> services used by the project; adjust paths and commands to match the
> checked-in configuration.

### Prerequisites

-   Python version compatible with the backend dependency files.
-   PostgreSQL.
-   Docker Desktop (used for the local Redis container in the Windows
    development setup).
-   Redis.
-   Node.js only if required by the frontend tooling in the repository.
-   API credentials for whichever hosted LLM provider is enabled.

### General setup outline

1.  Clone the repository:

    ``` bash
    git clone https://github.com/GayathriKarthikeya9871/OMNICheck-deep.git
    cd OMNICheck-deep
    ```

2.  Create and activate a Python virtual environment in the backend
    directory:

    ``` bash
    cd backend
    python -m venv .venv
    ```

    Windows PowerShell:

    ``` powershell
    .\.venv\Scripts\Activate.ps1
    ```

    Windows Command Prompt:

    ``` bat
    .venv\Scripts\activate
    ```

3.  Install the backend dependencies using the repository's dependency
    file. For a `requirements.txt` setup:

    ``` bash
    pip install -r requirements.txt
    ```

4.  Configure the required environment variables using the repository's
    example configuration, if present. Do not commit real secrets.

5.  Start PostgreSQL using the database configuration expected by the
    application.

6.  Start Redis using the repository's Docker configuration or the
    equivalent local Redis setup. If a `docker-compose.yml` service is
    provided, use the service name and command defined there.

7.  Start the Celery worker using the Celery application/module path
    defined in the backend source.

8.  Start the FastAPI application using the actual ASGI import path in
    the repository. FastAPI commonly exposes interactive API
    documentation at `/docs` when enabled.

9.  Start the frontend using the commands in its package configuration,
    if applicable.

Do not copy commands from this section blindly if the repository's
actual entry points or service definitions differ.

------------------------------------------------------------------------

## Environment Configuration

Use an environment file such as `.env` only if the application expects
one. Typical configuration categories include:

  -----------------------------------------------------------------------
  Configuration category              Purpose
  ----------------------------------- -----------------------------------
  Database URL                        PostgreSQL connection

  Redis broker URL                    Celery message broker connection

  Groq API key / model                Groq inference access

  Gemini API key / model              Gemini provider access, if enabled

  Ollama host / model                 Local or remote Ollama access, if
                                      enabled

  CORS / frontend origin              Browser-to-API access configuration

  Application secrets                 Authentication/session/security
                                      configuration, if used
  -----------------------------------------------------------------------

The exact variable names and defaults are defined by the current source
code and environment example files.

**Never commit API keys, passwords, database credentials, tokens,
private candidate documents, or production `.env` files.** Keep an
`.env.example` with placeholder values instead.

------------------------------------------------------------------------

## Security and Responsible Use

-   Keep provider API keys and database credentials outside version
    control.
-   Restrict access to candidate resumes, interview transcripts, and
    compliance documents.
-   Apply appropriate authentication and authorization before deploying
    the platform for real organizational use.
-   Treat LLM outputs as suggestions requiring review, not as guaranteed
    facts.
-   Preserve source evidence for important compliance findings.
-   Do not treat missing evidence as proof of compliance or
    non-compliance.
-   Do not treat browser focus/full-screen events as conclusive evidence
    of candidate misconduct.
-   Keep human reviewers responsible for final compliance and
    recruitment decisions.
-   Follow applicable privacy, employment, data-protection, and
    organizational policies when processing personal or confidential
    information.

------------------------------------------------------------------------

## Current Scope and Limitations

-   The platform is an AI-assisted decision-support system, not an
    autonomous compliance authority or hiring system.
-   LLM outputs may contain errors, omissions, or unsupported
    conclusions.
-   Speech recognition depends on browser and operating-system support
    and may require microphone permission.
-   OCR support should only be claimed for formats and workflows that
    are explicitly implemented and configured.
-   The exact active LLM provider and fallback behavior depend on
    runtime configuration.
-   The V1--V8 labels refer to staged workflow/benchmark configurations,
    not independently trained models.
-   The Control Kernel is a conceptual description of the shared backend
    foundation, not a separate OS kernel.
-   Multi-agent terminology should not be interpreted as proof that
    every processing stage is a fully autonomous agent.

------------------------------------------------------------------------

## Future Enhancements

Potential areas for continued development include:

-   Stronger evaluation datasets and repeatable benchmark reporting.
-   More extensive evidence provenance and reviewer-facing explanations.
-   Additional document extraction and OCR support where required.
-   Improved uncertainty calibration and contradiction handling.
-   More browser-compatible speech interaction and transcript
    correction.
-   Expanded audit logs, access controls, and deployment monitoring.
-   Human feedback loops for reviewing and improving AI-assisted
    assessments.

------------------------------------------------------------------------

## Repository

**GitHub:** https://github.com/GayathriKarthikeya9871/OMNICheck-deep

For implementation details, configuration, dependency versions, and
exact run commands, refer to the source files and configuration
committed in the repository.

------------------------------------------------------------------------

*OMNI-CHECK --- Orchestrating intelligent verification and evaluation
with evidence, structure, and human oversight.*
