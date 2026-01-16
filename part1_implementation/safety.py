"""
Basic rule-based safety filter for generated text.
"""

BLOCKLIST = [
    "kill",
    "terrorist",
    "hate",
    "violence",
    "bomb"
]

def is_safe(text: str) -> bool:
    """
    Returns False if unsafe content is detected.
    """
    text = text.lower()
    for word in BLOCKLIST:
        if word in text:
            return False
    return True
