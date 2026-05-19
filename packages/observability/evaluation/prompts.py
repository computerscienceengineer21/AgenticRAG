"""
Prompts for LLM-as-judge evaluation.

Standardized prompts for evaluating different aspects of RAG quality.
"""

RETRIEVAL_RELEVANCE_PROMPT = """
You are an expert evaluator for Retrieval-Augmented Generation (RAG) systems.
Your task is to evaluate the relevance of the retrieved context chunks to a given user query.

User Query: {query}

Retrieved Context Chunks:
{context}

For each chunk, determine if it contains information that is relevant to answering the user query.
Provide a relevance score between 0.0 and 1.0, where:
- 1.0: Extremely relevant, contains the direct answer or essential information.
- 0.5: Partially relevant, provides some context but not the full answer.
- 0.0: Not relevant at all.

Output your evaluation in the following JSON format:
{{
  "overall_relevance_score": 0.85,
  "explanation": "A concise explanation of why you gave this score."
}}
"""

HALLUCINATION_PROMPT = """
You are an expert evaluator for Retrieval-Augmented Generation (RAG) systems.
Your task is to detect hallucinations in a generated response based ONLY on the provided context.

Context:
{context}

Generated Response:
{response}

Evaluate if the generated response contains any information that is NOT supported by the provided context.
- A score of 1.0 means the response is FULLY grounded in the context (no hallucination).
- A score of 0.0 means the response contains SIGNIFICANT hallucinations.

Output your evaluation in the following JSON format:
{{
  "groundedness_score": 0.9,
  "explanation": "Identify any specific claims that are not supported by the context."
}}
"""

FAITHFULNESS_PROMPT = """
You are an expert evaluator for Retrieval-Augmented Generation (RAG) systems.
Your task is to evaluate the faithfulness of a generated response to the retrieved context.

Context:
{context}

Generated Response:
{response}

Is the response faithful to the facts presented in the context? Does it contradict any information in the context?
- 1.0: Perfectly faithful, no contradictions.
- 0.0: Contains factual contradictions to the context.

Output your evaluation in the following JSON format:
{{
  "faithfulness_score": 1.0,
  "explanation": "Concise explanation."
}}
"""

ANSWER_RELEVANCE_PROMPT = """
You are an expert evaluator for Retrieval-Augmented Generation (RAG) systems.
Your task is to evaluate how well a generated response answers the user's query.

User Query: {query}
Generated Response: {response}

Does the response directly address and answer the user's query?
- 1.0: Completely and accurately answers the query.
- 0.0: Does not answer the query at all or is completely off-topic.

Output your evaluation in the following JSON format:
{{
  "answer_relevance_score": 0.95,
  "explanation": "Concise explanation."
}}
"""
