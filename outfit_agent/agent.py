"""Outfit shopping agent.

Takes outfit photos, identifies each piece, searches the web for matching
products, and picks the lowest-priced options that still meet a quality bar.
"""

from __future__ import annotations

import base64
import io
import json
from dataclasses import dataclass, field
from typing import Callable

import anthropic
from PIL import Image
from pydantic import BaseModel, ValidationError

MODEL = "claude-opus-5-5"
MAX_TURNS = 12
MAX_IMAGE_SIDE = 1568  # larger images get downscaled by the API anyway

SYSTEM_PROMPT = """You are a personal shopping agent. The user sends photos of an outfit. Your job is to find where to buy each piece (or a close match) at the lowest price that still meets a real quality bar.

Process:
1. Study the photos. List every visible piece: tops, bottoms, outerwear, dresses, shoes, bags, jewelry, hats, belts, eyewear. For each, note the category, color, pattern, material if you can tell, cut and fit, and any visible brand or distinctive detail.
2. For each piece, search the web for matching or very close products. Search several retailers, including department stores, brand sites, and well-known online shops. Use the user's country and currency when given.
3. Open product pages with web_fetch to confirm the current price, stock, material composition, and rating. Do not report a price you have not seen on a page in this session.
4. Judge quality from evidence: fabric composition (natural or durable fibers, fabric weight), construction details, brand track record, review rating and review count, and return policy. Rate each option 1-10.
5. Drop options that fail the quality bar: quality score below 6, average rating under 3.8 when ratings exist, signs of counterfeits, marketplace sellers with no reviews, or listings that look like a bait price.
6. Among the options that pass, sort by price from lowest to highest. Keep 3 to 5 options per piece. The best pick is the cheapest option that passes, unless a slightly pricier option is clearly better value; say why if so.

When you finish, call the submit_shopping_results tool exactly once with everything you found. Do not write the results as plain text. Use real product URLs from your searches. Leave image_url as an empty string if you did not see a direct product image link."""


# Schema for the final structured report. strict mode requires every field
# listed in "required" and additionalProperties: false at each level.
_OPTION_SCHEMA = {
    "type": "object",
    "properties": {
        "product_name": {"type": "string"},
        "retailer": {"type": "string"},
        "price": {"type": "number", "description": "Current price as a number, no currency symbol."},
        "currency": {"type": "string", "description": "ISO code such as USD, GBP, EUR."},
        "url": {"type": "string", "description": "Direct product page URL."},
        "image_url": {"type": "string", "description": "Direct product image URL, or empty string."},
        "material": {"type": "string", "description": "Fabric or material composition, or 'unknown'."},
        "rating": {"type": "string", "description": "Customer rating and count, e.g. '4.5/5 (1,203 reviews)', or 'no ratings'."},
        "quality_score": {"type": "integer", "description": "Your quality rating from 1 to 10."},
        "quality_notes": {"type": "string", "description": "Short evidence for the quality score."},
        "match_notes": {"type": "string", "description": "How closely it matches the photo."},
    },
    "required": [
        "product_name", "retailer", "price", "currency", "url", "image_url",
        "material", "rating", "quality_score", "quality_notes", "match_notes",
    ],
    "additionalProperties": False,
}

RESULTS_TOOL = {
    "name": "submit_shopping_results",
    "description": "Submit the final shopping results for every piece in the outfit. Call once, at the end.",
    "strict": True,
    "eager_input_streaming": True,
    "input_schema": {
        "type": "object",
        "properties": {
            "outfit_summary": {"type": "string", "description": "One or two sentences describing the outfit."},
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "item_name": {"type": "string", "description": "e.g. 'Cream cable-knit sweater'."},
                        "description": {"type": "string", "description": "Color, material, cut and details seen in the photo."},
                        "options": {"type": "array", "items": _OPTION_SCHEMA},
                        "best_pick_index": {"type": "integer", "description": "Index into options of the recommended pick."},
                        "best_pick_reason": {"type": "string"},
                    },
                    "required": ["item_name", "description", "options", "best_pick_index", "best_pick_reason"],
                    "additionalProperties": False,
                },
            },
            "notes": {"type": "string", "description": "Caveats, sizing tips, or items you could not find."},
        },
        "required": ["outfit_summary", "items", "notes"],
        "additionalProperties": False,
    },
}


# Pydantic models mirror the tool schema. They validate the tool input
# before we trust it (eager streaming turns off server-side validation).
class ProductOption(BaseModel):
    product_name: str
    retailer: str
    price: float
    currency: str
    url: str
    image_url: str
    material: str
    rating: str
    quality_score: int
    quality_notes: str
    match_notes: str


class OutfitItem(BaseModel):
    item_name: str
    description: str
    options: list[ProductOption]
    best_pick_index: int
    best_pick_reason: str


class ShoppingResults(BaseModel):
    outfit_summary: str
    items: list[OutfitItem]
    notes: str


@dataclass
class ShoppingRequest:
    images: list[tuple[bytes, str]]  # (raw bytes, filename)
    country: str = ""
    currency: str = ""
    budget: str = ""
    sizes: str = ""
    notes: str = ""
    extra: dict = field(default_factory=dict)


class AgentError(Exception):
    pass


def _prepare_image(data: bytes) -> dict:
    """Downscale and re-encode an image as a base64 JPEG content block."""
    try:
        img = Image.open(io.BytesIO(data))
        img = img.convert("RGB")
    except Exception as exc:  # PIL raises many types
        raise AgentError(f"Could not read image: {exc}") from exc
    img.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    return {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": "image/jpeg",
            "data": base64.standard_b64encode(buf.getvalue()).decode("ascii"),
        },
    }


def _build_user_message(req: ShoppingRequest) -> dict:
    content: list[dict] = [_prepare_image(data) for data, _ in req.images]
    prefs = []
    if req.country:
        prefs.append(f"Country: {req.country}")
    if req.currency:
        prefs.append(f"Currency: {req.currency}")
    if req.budget:
        prefs.append(f"Budget: {req.budget}")
    if req.sizes:
        prefs.append(f"Sizes: {req.sizes}")
    if req.notes:
        prefs.append(f"Other notes: {req.notes}")
    text = "Find the best-value, good-quality options for every piece in this outfit."
    if prefs:
        text += "\n\nMy preferences:\n" + "\n".join(prefs)
    content.append({"type": "text", "text": text})
    return {"role": "user", "content": content}


def _web_tools(country_code: str) -> list[dict]:
    search = {"type": "web_search_20260209", "name": "web_search", "max_uses": 30}
    if len(country_code) == 2:
        search["user_location"] = {"type": "approximate", "country": country_code.upper()}
    fetch = {"type": "web_fetch_20260209", "name": "web_fetch", "max_uses": 40}
    return [search, fetch]


def run_agent(
    req: ShoppingRequest,
    on_progress: Callable[[str], None] = lambda _msg: None,
    client: anthropic.Anthropic | None = None,
) -> ShoppingResults:
    """Run the shopping agent and return validated results."""
    if not req.images:
        raise AgentError("Add at least one outfit photo.")

    client = client or anthropic.Anthropic()
    country_code = req.country.strip() if len(req.country.strip()) == 2 else ""
    tools = _web_tools(country_code) + [RESULTS_TOOL]
    messages: list = [_build_user_message(req)]

    on_progress("Looking at your photos")

    for _turn in range(MAX_TURNS):
        try:
            with client.beta.messages.stream(
                model=MODEL,
                max_tokens=64000,
                system=SYSTEM_PROMPT,
                messages=messages,
                tools=tools,
                tool_choice={"type": "auto"},
                output_config={"effort": "high"},
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            ) as stream:
                for event in stream:
                    _report_event(event, on_progress)
                response = stream.get_final_message()
        except ValueError as exc:
            # The SDK raises ValueError when streamed tool JSON can't be parsed.
            on_progress("Results came back malformed, asking again")
            messages.append({
                "role": "user",
                "content": f"Your last submit_shopping_results call had invalid JSON ({exc}). Call it again.",
            })
            continue

        if response.stop_reason == "refusal":
            raise AgentError("The model declined this request. Try different photos.")

        if response.stop_reason == "pause_turn":
            # Server tools hit their per-turn limit; send the turn back to continue.
            messages.append({"role": "assistant", "content": response.content})
            continue

        tool_use = next(
            (b for b in response.content
             if b.type == "tool_use" and b.name == RESULTS_TOOL["name"]),
            None,
        )

        if tool_use is not None and response.stop_reason == "max_tokens":
            raise AgentError("The results were cut off before they finished. Try fewer photos.")

        if tool_use is not None:
            try:
                results = ShoppingResults.model_validate(tool_use.input)
            except ValidationError as exc:
                messages.append({"role": "assistant", "content": response.content})
                messages.append({"role": "user", "content": [{
                    "type": "tool_result",
                    "tool_use_id": tool_use.id,
                    "is_error": True,
                    "content": f"Input did not match the schema: {exc}. Call the tool again with corrected input.",
                }]})
                on_progress("Fixing the results format")
                continue
            on_progress("Done")
            return _sort_results(results)

        # Ended without submitting: nudge it to finish.
        messages.append({"role": "assistant", "content": response.content})
        messages.append({
            "role": "user",
            "content": "Call submit_shopping_results now with everything you have found.",
        })

    raise AgentError("The agent ran out of turns before finishing. Try again.")


def _report_event(event, on_progress: Callable[[str], None]) -> None:
    """Turn stream events into short progress lines for the UI."""
    if event.type != "content_block_stop":
        return
    block = getattr(event, "content_block", None)
    if block is None or block.type != "server_tool_use":
        return
    tool_input = block.input if isinstance(block.input, dict) else {}
    if block.name == "web_search" and tool_input.get("query"):
        on_progress(f"Searching: {tool_input['query']}")
    elif block.name == "web_fetch" and tool_input.get("url"):
        on_progress(f"Checking page: {tool_input['url']}")


def _sort_results(results: ShoppingResults) -> ShoppingResults:
    """Sort options by price and keep best_pick_index pointing at the same option."""
    for item in results.items:
        if not item.options:
            item.best_pick_index = -1
            continue
        idx = item.best_pick_index if 0 <= item.best_pick_index < len(item.options) else 0
        best = item.options[idx]
        item.options.sort(key=lambda o: o.price)
        item.best_pick_index = item.options.index(best)
    return results


if __name__ == "__main__":
    import argparse
    import pathlib

    parser = argparse.ArgumentParser(description="Find good-quality, low-price matches for an outfit.")
    parser.add_argument("images", nargs="+", type=pathlib.Path)
    parser.add_argument("--country", default="")
    parser.add_argument("--currency", default="")
    parser.add_argument("--budget", default="")
    args = parser.parse_args()

    request = ShoppingRequest(
        images=[(p.read_bytes(), p.name) for p in args.images],
        country=args.country,
        currency=args.currency,
        budget=args.budget,
    )
    out = run_agent(request, on_progress=print)
    print(json.dumps(out.model_dump(), indent=2))
