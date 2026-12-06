"""LLM 3D spatial reasoning module.

Takes a Semantic Spatial Graph (SSG) + referential description prompt,
calls an LLM to reason about spatial relationships, and returns
the target category name.

The LLM always outputs a category name (it is never asked to say "UNCLEAR").
Quality is evaluated by downstream IoU.
"""

import re

from reasonsplat.reasoning.provider import get_llm_provider, load_api_keys


def parse_answer(response: str, valid_categories: set[str]) -> str:
    """Extract category name from LLM response.

    Strategy:
        1. Exact match against valid categories.
        2. Substring match (LLM may output extra punctuation or words).
        3. Fuzzy fallback: return the category with longest common substring.

    Args:
        response: Raw LLM response string.
        valid_categories: Set of valid category names from SSG.

    Returns:
        The best-matching category name from valid_categories.
    """
    response = response.strip().rstrip(".!?")

    # 1. Exact match
    if response in valid_categories:
        return response

    # 2. Substring match: LLM might say "The coffee mug" or "coffee mug."
    for cat in valid_categories:
        if cat in response or response in cat:
            return cat

    # 3. Fuzzy: longest common substring
    best_cat = max(valid_categories, key=lambda c: _lcs_len(response.lower(), c.lower()))
    return best_cat


def _lcs_len(a: str, b: str) -> int:
    """Length of longest common substring (simple DP for short strings)."""
    m, n = len(a), len(b)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    longest = 0
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if a[i - 1] == b[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
                longest = max(longest, dp[i][j])
    return longest


def llm_reason(
    ssg_text: str,
    refer_prompt: str,
    valid_categories: set[str],
    provider: str = "kimi",
    keys: dict[str, str] | None = None,
    model: str | None = None,
    timeout: int | None = None,
    enable_reasoning: bool = False,
) -> str:
    """Run LLM spatial reasoning over an SSG to answer a referential query.

    Args:
        ssg_text: Serialized SSG text (output of :func:`ssg_to_text`).
        refer_prompt: Referential description query.
        valid_categories: Set of valid category names.
        provider: LLM provider name (``"kimi"``, ``"qwen"``,
            ``"qwen3.8-flash"``, ``"deepseek"``, or ``"deepseek-flash"``).
        keys: API keys dict. Loaded from environment variables if ``None``.
        model: Model name override. Uses provider default if ``None``.
        timeout: Request timeout. Uses provider default if ``None``.
        enable_reasoning: Enable chain-of-thought reasoning (default: ``False``).

    Returns:
        Predicted category name (always one of *valid_categories*).
    """
    if keys is None:
        keys = load_api_keys()

    system_msg = (
        "You are a 3D spatial reasoning assistant.\n\n"
        "I will give you a list of objects in a 3D scene with their spatial data. "
        "Each entry shows:\n"
        "  - pos (x, y, z): centroid position in metres\n"
        "  - bbox [xmin,xmax, ymin,ymax, zmin,zmax]: axis-aligned extent\n"
        "  - shape: long / flat / round / irregular (from bbox proportions)\n\n"
        "Your task: given a referential query (a natural language description "
        "that points to an object using spatial relationships, e.g. \"the object "
        "between the plate and the bear\"), determine which listed object is "
        "being described.\n\n"
        "Use both the spatial data AND your common-sense understanding of the "
        "physical world. For example:\n"
        "  - Objects with close centroids and similar height bands are likely on "
        "the same surface and near each other.\n"
        "  - A small object directly above a larger one with aligned bbox is "
        "probably \"on\" or \"on top of\" it.\n"
        "  - An object between two others in natural language doesn't require "
        "perfect collinearity — broad spatial intermediacy is enough.\n\n"
        "Important:\n"
        "  - The object list may be incomplete or use different wording than the "
        "query. Connect query terms to listed objects by semantic similarity, not "
        "exact string match (e.g. \"mug\" ≈ \"cup\", \"sofa\" ≈ \"couch\").\n"
        "  - If the exact category isn't listed, pick the object whose spatial "
        "characteristics best fit the description.\n"
        "  - If multiple objects are plausible, choose the most spatially "
        "consistent match.\n"
        "  - Never say \"not found\" or \"UNCLEAR\". Always pick the best match.\n\n"
        "Output ONLY the exact category name — no explanation, no punctuation, "
        "no other text.\n\n"
        "Examples:\n"
        "  Query: the object between the plate and the bear\n"
        "  Answer: coffee mug\n\n"
        "  Query: the red fruit on the cookbook\n"
        "  Answer: green apple\n\n"
        "  Query: the thing next to the kettle\n"
        "  Answer: tea cup\n\n"
        "Each query is independent."
    )

    user_msg = f"{ssg_text}\n\nQuery: {refer_prompt}\n\nAnswer:"

    messages = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]

    provider_fn = get_llm_provider(provider)
    response = provider_fn(
        messages, keys, model=model, timeout=timeout,
        enable_reasoning=enable_reasoning,
    )
    answer = parse_answer(response, valid_categories)

    return answer


def llm_reason_multi(
    ssg_text: str,
    refer_prompts: list[str],
    valid_categories: set[str],
    provider: str = "kimi",
    keys: dict[str, str] | None = None,
    model: str | None = None,
    timeout: int | None = None,
    enable_reasoning: bool = False,
) -> list[str]:
    """Batch LLM spatial reasoning for multiple queries (no conversational memory).

    Each query is sent as an independent ``system + SSG + query`` request.
    No turn-by-turn history is retained, so every round has the same constant
    context length and avoids the compounding latency of multi-turn sessions.

    Args:
        ssg_text: Serialized SSG text (output of :func:`ssg_to_text`).
        refer_prompts: Multiple referential description queries.
        valid_categories: Set of valid category names.
        provider: LLM provider name.
        keys: API keys dict. Loaded from environment variables if ``None``.
        model: Model name override. Uses provider default if ``None``.
        timeout: Request timeout. Uses provider default if ``None``.
        enable_reasoning: Enable chain-of-thought reasoning (default: ``False``).

    Returns:
        List of predicted category names (one per query).
    """
    if keys is None:
        keys = load_api_keys()

    system_msg = (
        "You are a 3D spatial reasoning assistant.\n\n"
        "I will give you a list of objects in a 3D scene with their spatial data. "
        "Each entry shows:\n"
        "  - pos (x, y, z): centroid position in metres\n"
        "  - bbox [xmin,xmax, ymin,ymax, zmin,zmax]: axis-aligned extent\n"
        "  - shape: long / flat / round / irregular (from bbox proportions)\n\n"
        "Your task: given a referential query (a natural language description "
        "that points to an object using spatial relationships, e.g. \"the object "
        "between the plate and the bear\"), determine which listed object is "
        "being described.\n\n"
        "Use both the spatial data AND your common-sense understanding of the "
        "physical world. For example:\n"
        "  - Objects with close centroids and similar height bands are likely on "
        "the same surface and near each other.\n"
        "  - A small object directly above a larger one with aligned bbox is "
        "probably \"on\" or \"on top of\" it.\n"
        "  - An object between two others in natural language doesn't require "
        "perfect collinearity — broad spatial intermediacy is enough.\n\n"
        "Important:\n"
        "  - The object list may be incomplete or use different wording than the "
        "query. Connect query terms to listed objects by semantic similarity, not "
        "exact string match (e.g. \"mug\" ≈ \"cup\", \"sofa\" ≈ \"couch\").\n"
        "  - If the exact category isn't listed, pick the object whose spatial "
        "characteristics best fit the description.\n"
        "  - If multiple objects are plausible, choose the most spatially "
        "consistent match.\n"
        "  - Never say \"not found\" or \"UNCLEAR\". Always pick the best match.\n\n"
        "Output ONLY the exact category name — no explanation, no punctuation, "
        "no other text.\n\n"
        "Examples:\n"
        "  Query: the object between the plate and the bear\n"
        "  Answer: coffee mug\n\n"
        "  Query: the red fruit on the cookbook\n"
        "  Answer: green apple\n\n"
        "  Query: the thing next to the kettle\n"
        "  Answer: tea cup\n\n"
        "Each query is independent."
    )

    provider_fn = get_llm_provider(provider)
    answers: list[str] = []

    for i, prompt in enumerate(refer_prompts):
        user_msg = f"{ssg_text}\n\nQuery: {prompt}\n\nAnswer:"
        messages = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ]
        print(f"    [{i}] calling {provider}...", end="", flush=True)
        response = provider_fn(
            messages, keys, model=model, timeout=timeout,
            enable_reasoning=enable_reasoning,
        )
        answer = parse_answer(response, valid_categories)
        print(f" → {answer}")
        answers.append(answer)

    return answers
