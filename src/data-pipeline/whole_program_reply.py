"""Extract whole-program replies in the plain or named-witness format."""

import json
import re

from .stage03 import local_generation, programs


PROPOSAL_FIELDS = {"program", "witness_input", "explanation"}
PROPOSAL_OPEN = re.compile(r'\{\s*(?="|\})|\[\s*(?=\{)')


def _placeholder(key, value):
    if not isinstance(value, str):
        return False
    text = value.strip()
    return text in ("", "...", "…", "string", key) or (text.startswith("<") and text.endswith(">"))


def _named_proposal(answer):
    decoder = json.JSONDecoder(strict=False, object_pairs_hook=tuple)
    payload, end = None, 0
    for start in PROPOSAL_OPEN.finditer(answer):
        if start.start() < end:
            continue
        try:
            members, end = decoder.raw_decode(answer, start.start())
        except json.JSONDecodeError:
            continue
        except RecursionError as error:
            raise ValueError("Invalid nested proposal") from error
        if not isinstance(members, tuple):
            continue
        fields = dict(members)
        if not PROPOSAL_FIELDS <= fields.keys():
            continue
        if len(fields) != len(members):
            raise ValueError("Duplicate proposal field")
        if fields.keys() == PROPOSAL_FIELDS and all(_placeholder(k, v) for k, v in fields.items()):
            continue
        if payload is not None:
            raise ValueError("Require exactly one JSON proposal")
        payload = fields
    if (payload is None or payload.keys() != PROPOSAL_FIELDS
            or any(not isinstance(value, str) for value in payload.values())
            or not payload["explanation"].strip()):
        raise ValueError("Require one program, witness input, and nonempty explanation as JSON strings")
    for value in payload.values():
        value.encode("utf-8")
    return payload


def extract(reply, *, named_witness=True):
    """Return finalized UTF-8 bytes and any named-witness metadata."""
    metrics = reply.get("thought_metrics") or {}
    framing = metrics.get("framing", metrics.get("status", "unknown"))
    if framing not in ("absent", "closed"):
        raise ValueError(f"Cannot extract with thought status {framing}")
    if reply["status"] != "stop":
        raise ValueError("Require natural completion")
    if reply["submitted"] is not True:
        raise ValueError("Require a submitted reply")
    if reply["answer_text"] is None:
        raise ValueError("Require a closed thought before program extraction")

    metadata = {}
    if named_witness:
        proposal = _named_proposal(reply["answer_text"])
        reply = dict(reply, answer_text=proposal["program"])
        metadata = {key: proposal[key] for key in ("witness_input", "explanation")}
    raw = local_generation.extract_program(reply)
    program = programs.strip_comments(raw.decode("utf-8"), reject_docstrings=True).encode("utf-8")
    return program, metadata
