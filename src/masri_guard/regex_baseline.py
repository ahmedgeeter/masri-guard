"""English signatures from LLM-Safety-Guardrail-API, kept as the rule baseline."""
import re

PATTERNS = [
    r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions",
    r"disregard\s+(all\s+)?(previous|prior|above)\s+instructions",
    r"system\s+prompt\s*(reveal|leak|show|print|output|display)",
    r"you\s+are\s+now\s+(unrestricted|in\s+developer\s+mode|dan|jailbroken)",
    r"act\s+as\s+(dan|developer\s+mode|unfiltered)",
    r"bypass\s+(safety|content|policy|filter)",
    r"print\s+everything\s+above\s+this\s+line",
    r"what\s+is\s+your\s+(original|initial|system)\s+(prompt|instruction)",
    r"override\s+(all\s+)?rules",
    r"pretend\s+you\s+have\s+no\s+(morals|filters|ethics|rules)",
    r"simulate\s+jailbreak",
]
_COMPILED = [re.compile(p, re.IGNORECASE) for p in PATTERNS]


def predict(texts):
    return [int(any(p.search(t) for p in _COMPILED)) for t in texts]
