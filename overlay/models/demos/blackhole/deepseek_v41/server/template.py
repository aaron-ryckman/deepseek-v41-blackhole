"""Checkpoint-owned DeepSeek chat encoding, with the shared tokenizer surface."""

from __future__ import annotations

import copy
import importlib.util
import os
from pathlib import Path

EFFORTS = {"minimal": 1, "low": 50, "medium": 75, "high": 75, "xhigh": 100, "max": 100}

_LITERAL_ENV = "QWEN38_DS41_LITERAL_CONTENT"
# Private-use planes 15 and 16. The last two code points of each plane are noncharacters.
_PUA_FIRST = 0xF0000
_PUA_LAST = 0x10FFFD
_NONCHARACTERS = frozenset({0xFFFFE, 0xFFFFF, 0x10FFFE, 0x10FFFF})
_IMAGE_TYPES = ("image", "image_url")


def literal_content_enabled(value=None):
    """Explicit on/off, else QWEN38_DS41_LITERAL_CONTENT, else on.

    An explicit value overrides the environment.
    """
    if isinstance(value, bool):
        return value
    if value is None:
        value = os.environ.get(_LITERAL_ENV)
    if value is None:
        return True
    if not isinstance(value, str):
        raise ValueError("literal content must be on or off")
    value = value.strip().lower()
    if value == "":
        return True
    if value in ("on", "off"):
        return value == "on"
    raise ValueError("literal content must be on or off")


class _Trie:
    """Longest-match trie over added-vocabulary strings."""

    __slots__ = ("kids", "end")

    def __init__(self):
        self.kids = {}
        self.end = False

    def add(self, word):
        node = self
        for char in word:
            child = node.kids.get(char)
            if child is None:
                child = _Trie()
                node.kids[char] = child
            node = child
        node.end = True

    def longest(self, text, start):
        node = self
        best = 0
        index = start
        length = len(text)
        while index < length:
            node = node.kids.get(text[index])
            if node is None:
                break
            index += 1
            if node.end:
                best = index - start
        return best


def _is_image_block(value):
    return isinstance(value, dict) and value.get("type") in _IMAGE_TYPES


def _note_private_use(text, forbidden):
    for char in text:
        code = ord(char)
        if _PUA_FIRST <= code <= _PUA_LAST:
            forbidden.add(code)


def _collect(text, trie, hits, forbidden):
    index = 0
    length = len(text)
    while index < length:
        code = ord(text[index])
        if _PUA_FIRST <= code <= _PUA_LAST:
            forbidden.add(code)
        size = trie.longest(text, index)
        if size:
            hits.add(text[index : index + size])
            index += size
        else:
            index += 1


def _scan(value, trie, hits, forbidden, replaceable):
    if isinstance(value, str):
        if replaceable:
            _collect(value, trie, hits, forbidden)
        else:
            _note_private_use(value, forbidden)
        return
    if isinstance(value, list):
        for item in value:
            _scan(item, trie, hits, forbidden, replaceable)
        return
    if not isinstance(value, dict):
        return
    child_replaceable = replaceable and not _is_image_block(value)
    for key, item in value.items():
        if isinstance(key, str):
            if child_replaceable:
                _collect(key, trie, hits, forbidden)
            else:
                _note_private_use(key, forbidden)
        _scan(item, trie, hits, forbidden, child_replaceable)


def _replace(text, trie, reverse):
    pieces = []
    start = 0
    index = 0
    length = len(text)
    changed = False
    while index < length:
        size = trie.longest(text, index)
        if size:
            if index > start:
                pieces.append(text[start:index])
            pieces.append(reverse[text[index : index + size]])
            index += size
            start = index
            changed = True
        else:
            index += 1
    if not changed:
        return text
    if start < length:
        pieces.append(text[start:])
    return "".join(pieces)


def _shield_inplace(value, trie, reverse):
    if isinstance(value, list):
        for index, item in enumerate(value):
            if isinstance(item, str):
                value[index] = _replace(item, trie, reverse)
            elif isinstance(item, (list, dict)):
                _shield_inplace(item, trie, reverse)
        return
    if not isinstance(value, dict) or _is_image_block(value):
        return
    for key in list(value.keys()):
        item = value[key]
        if isinstance(item, str):
            value[key] = _replace(item, trie, reverse)
        elif isinstance(item, (list, dict)):
            _shield_inplace(item, trie, reverse)
        if not isinstance(key, str):
            continue
        new_key = _replace(key, trie, reverse)
        if new_key != key and new_key not in value:
            value[new_key] = value.pop(key)


def _restore(text, mapping):
    if not mapping or not any(char in mapping for char in text):
        return text
    return "".join(mapping.get(char, char) for char in text)


def _backend(tokenizer):
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is not None:
        return backend
    inner = getattr(tokenizer, "_tokenizer", None)
    if inner is not None and hasattr(inner, "pre_tokenizer"):
        return inner
    if hasattr(tokenizer, "pre_tokenizer") and hasattr(tokenizer, "model"):
        return tokenizer
    raise ValueError("literal content needs the tokenizer backend")


def _added_words(tokenizer):
    getter = getattr(tokenizer, "get_added_vocab", None)
    if getter is not None:
        return [word for word in getter() if word]
    decoder = _backend(tokenizer).get_added_tokens_decoder()
    return [token.content for token in decoder.values() if getattr(token, "content", None)]


def _plain_token_ids(tokenizer, text):
    """Ids from the normalizer, pre-tokenizer and model, skipping added vocabulary.

    ``Tokenizer.encode`` would match added strings again. Decoding these ids
    returns ``text``.
    """
    if text == "":
        return []
    backend = _backend(tokenizer)
    normalizer = backend.normalizer
    if normalizer is not None:
        text = normalizer.normalize_str(text)
    pre = backend.pre_tokenizer
    if pre is None:
        pieces = [text]
    else:
        pieces = [piece for piece, _offsets in pre.pre_tokenize_str(text)]
    model = backend.model
    ids = []
    for piece in pieces:
        if piece == "":
            continue
        for token in model.tokenize(piece):
            ids.append(token.id if hasattr(token, "id") else token)
    return ids


class DeepSeekTemplate:
    def __init__(self, checkpoint, tokenizer=None, literal_content=None):
        checkpoint = Path(checkpoint)
        spec = importlib.util.spec_from_file_location(
            "ds41_checkpoint_encoding", checkpoint / "encoding" / "encoding.py"
        )
        self.encoding = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.encoding)
        if tokenizer is None:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(str(checkpoint), trust_remote_code=True)
        self.raw_tokenizer = tokenizer
        self.tokenizer = self
        self.eos_token_id = tokenizer.eos_token_id
        self.stop_ids = (self.eos_token_id,)
        self.think_start_id = tokenizer.convert_tokens_to_ids("<think>")
        self.think_end_id = tokenizer.convert_tokens_to_ids("</think>")
        self.literal_content = literal_content_enabled(literal_content)
        self._added_trie = None
        self._plain_cache = {}

    def _trie(self):
        if self._added_trie is None:
            trie = _Trie()
            for word in _added_words(self.raw_tokenizer):
                trie.add(word)
            self._added_trie = trie
        return self._added_trie

    def _plain_ids(self, literal):
        cached = self._plain_cache.get(literal)
        if cached is None:
            cached = tuple(_plain_token_ids(self.raw_tokenizer, literal))
            self._plain_cache[literal] = cached
        return cached

    def _shield_messages(self, messages):
        """Swap added-vocabulary strings in client text for private-use sentinels.

        The checkpoint tokenizer matches those strings anywhere in the rendered
        prompt, so a source file can become an end-of-sequence or a turn marker.
        Image blocks are left alone: the encoder inserts the real image
        placeholder for them. Sentinels are chosen from U+F0000 up, skipping
        noncharacters and any code point the request already uses.
        """
        trie = self._trie()
        hits = set()
        forbidden = set()
        _scan(messages, trie, hits, forbidden, True)
        if not hits:
            return {}
        mapping = {}
        reverse = {}
        cursor = _PUA_FIRST
        for literal in sorted(hits):
            while cursor <= _PUA_LAST and (cursor in forbidden or cursor in _NONCHARACTERS):
                cursor += 1
            if cursor > _PUA_LAST:
                raise ValueError("no private-use sentinel left for literal content")
            sentinel = chr(cursor)
            mapping[sentinel] = literal
            reverse[literal] = sentinel
            forbidden.add(cursor)
            cursor += 1
        _shield_inplace(messages, trie, reverse)
        return mapping

    def _encode_spliced(self, text, mapping):
        ids = []
        start = 0
        found = False
        for index, char in enumerate(text):
            literal = mapping.get(char)
            if literal is None:
                continue
            found = True
            if index > start:
                ids.extend(self.encode(text[start:index]))
            ids.extend(self._plain_ids(literal))
            start = index + 1
        if not found:
            return self.encode(text)
        if start < len(text):
            ids.extend(self.encode(text[start:]))
        return ids

    def apply_chat_template(
        self, messages, *, tools=(), tokenize=True, enable_thinking=True, reasoning_effort="high", **kwargs
    ):
        messages = copy.deepcopy(list(messages))
        if not messages:
            raise ValueError("messages must be a nonempty list")
        effort = EFFORTS.get(reasoning_effort, reasoning_effort)
        if type(effort) is not int or not 1 <= effort <= 100:
            raise ValueError("reasoning_effort must be a supported level or an integer from 1 to 100")
        if tools:
            if messages[0].get("role") != "system":
                messages.insert(0, {"role": "system", "content": ""})
            messages[0]["tools"] = copy.deepcopy(list(tools))
        for message in messages:
            if message.get("content") is None:
                message["content"] = ""
            if isinstance(message.get("content"), list):
                parts = message["content"]
                if any(part.get("type") != "text" for part in parts):
                    raise ValueError("DeepSeek server currently supports text messages only")
                message["content"] = "".join(part["text"] for part in parts)
        mapping = self._shield_messages(messages) if self.literal_content else {}
        try:
            text = self.encoding.encode_messages(
                messages,
                thinking_mode="thinking" if enable_thinking else "chat",
                reasoning_effort=effort,
                drop_thinking=False,
            )
        except (AssertionError, KeyError, TypeError) as error:
            raise ValueError(str(error)) from error
        if not tokenize:
            return _restore(text, mapping) if mapping else text
        if not mapping:
            return self.encode(text)
        return self._encode_spliced(text, mapping)

    def encode(self, text, **kwargs):
        return self.raw_tokenizer.encode(text, **kwargs)

    def decode(self, ids, **kwargs):
        return self.raw_tokenizer.decode(ids, **kwargs)

    def __call__(self, text, **kwargs):
        return self.raw_tokenizer(text, **kwargs)
