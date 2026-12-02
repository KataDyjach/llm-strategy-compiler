"""Read the assistant's ordinary text from the provider's recorded content blocks."""


def provider_text(receipt):
    content = receipt.get("content")
    if not isinstance(content, list):
        raise RuntimeError("Missing provider content in receipt; reconcile before reusing it.")
    text_parts = []
    for block in content:
        if not isinstance(block, dict) or not isinstance(block.get("type"), str):
            raise RuntimeError("Malformed provider content block in receipt.")
        if block["type"] == "text":
            if not isinstance(block.get("text"), str):
                raise RuntimeError("Malformed text block in provider receipt.")
            text_parts.append(block["text"])
    answer = "".join(text_parts)
    if "_text" in receipt and receipt["_text"] != answer:
        raise RuntimeError("Saved answer differs from provider content; reconcile the receipt.")
    return answer
