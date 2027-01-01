---
title: The CAS AI Primer: Practical Guidance for Actuaries (2nd Edition)
official_url: https://www.casact.org/sites/default/files/2026-03/CAS-AI-Primer-Practical-Guidance-for-Actuaries.pdf
version_date: June 2026
---

Summary written for this project - read the original

## Specializing General LLMs for Actuarial Workflows

The June 2026 second edition of the CAS AI Primer outlines practical paths for tailoring general
large language models to actuarial tasks: prompt engineering (lowest cost, structured instructions
and few-shot examples), retrieval-augmented generation (RAG, connecting an LLM to curated external
documents without changing model weights), platform-native customization and reusable skills
(persisting instructions, reference files, and executable scripts), and fine-tuning (updating model
weights on curated domain corpora, requiring heavier engineering and compliance oversight). RAG
decouples reference documents from the underlying LLM, making model swaps simpler, though answer
quality depends directly on document organization and retrieval accuracy.

## Deterministic Arithmetic and Validation Controls

A central reliability principle emphasized throughout the Primer is separating narrative synthesis
from calculation: large language models are probabilistic text generators and unreliable
calculators, so all actuarial arithmetic must execute in deterministic code (such as Python or R)
while the assistant interprets questions, selects workflows, and structures commentary. Validation
should combine automated data reconciliations with human-in-the-loop expert review, cross-model
comparisons, prompt sensitivity testing, and adversarial red-teaming. Teams must actively guard
against hallucinations, automation bias (over-trusting AI outputs under deadline pressure),
confidentiality leakage into public endpoints, and prompt injection hidden inside external text.

## Agentic AI Adoption Levels and Safeguards

The Primer frames adoption across four tiers: Level 1 exploratory chatbots (unsuitable for
production), Level 2 specialized assistants and codified skills (the recommended starting point),
Level 3 enterprise infrastructure agents connected to internal systems, and Level 4 custom
multi-agent builds. Because agents chain actions and invoke tools, early errors can cascade and
weak environment scoping can cause severe operational damage. Best practices include codifying
explicit methodology rules before automation, validating intermediate checkpoints against multiple
prior periods with known results, pinning model versions, enforcing least-privilege read-only
access at the infrastructure layer, and isolating agents that read external content.

## Auditability, Governance, and Professional Accountability

Responsible corporate deployment requires interdisciplinary collaboration among actuaries,
engineering, IT security, data teams, risk management, legal, compliance, and internal audit,
alongside ongoing drift monitoring, fallback protocols, and awareness of compute footprint. All
prompts, tool invocations, and outputs should be retained as actuarial workpapers for peer review.
Under professional actuarial standards, accountability never shifts to the software: the assistant
prepares drafts and executes scripted checks, while the signing actuary exercises professional
judgment, reviews outputs, and remains responsible for the final work product.
