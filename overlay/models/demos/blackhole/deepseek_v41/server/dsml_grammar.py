# SPDX-License-Identifier: Apache-2.0
"""Structural mask for a V4.1 DSML tool call. Parameter values stay free.

The sampler may draw any token the request's sampler would, except at a tag,
an attribute name, a quote, or a closing tag inside an open calls block. Those
positions may only be a continuation of the grammar in ``server/protocol.py``
and ``reference/deepseek/encoding.py``. Nothing outside a calls block is masked.
"""

from __future__ import annotations

import json

from .protocol import CALLS_END, CALLS_START, DSML, parse_dsml_calls

CALLS_OPEN = CALLS_START
CALLS_CLOSE = CALLS_END
INVOKE_OPEN = f'<{DSML} invoke name="'
PARAM_OPEN = f'<{DSML} parameter name="'
INVOKE_CLOSE = f"</{DSML} invoke>"
PARAM_CLOSE = f"</{DSML} parameter>"
STRING_TRUE = ' string="true">'
STRING_FALSE = ' string="false">'
_WS = " \t\r\n"
_SCHEMAS = "### Available Tool Schemas\n\n"
_SCHEMAS_END = "\n\nYou MUST strictly follow"


def _prefix_suffix(text, target):
    """Longest suffix of ``text`` that is a prefix of ``target``."""
    limit = min(len(text), len(target))
    for length in range(limit, 0, -1):
        if target.startswith(text[-length:]):
            return text[-length:]
    return ""


def _flag(value):
    if value is True or value is False or value is None:
        return value
    return None


def _params_from_schema(params):
    """``{name: True}`` for a string, ``False`` for another JSON type, ``"free"`` if unnamed."""
    if params is None or params == "free":
        return "free"
    if not isinstance(params, dict) or "properties" not in params:
        return "free"
    props = params.get("properties") or {}
    if not isinstance(props, dict):
        return "free"
    out = {}
    for key, spec in props.items():
        if isinstance(spec, dict) and spec.get("type") == "string":
            out[str(key)] = True
        elif isinstance(spec, dict) and "type" in spec:
            out[str(key)] = False
        else:
            out[str(key)] = None
    return out


def _params(spec):
    if spec is None or spec == "free":
        return "free"
    if isinstance(spec, (list, tuple)):
        return {str(name): None for name in spec}
    if isinstance(spec, dict):
        if "properties" in spec or spec.get("type") == "object":
            return _params_from_schema(spec)
        return {str(key): _flag(value) for key, value in spec.items()}
    return "free"


def _one_tool(item):
    if not isinstance(item, dict):
        return None
    if isinstance(item.get("function"), dict):
        item = item["function"]
    name = item.get("name")
    if not name:
        return None
    if "parameters" in item:
        return str(name), _params_from_schema(item.get("parameters"))
    return str(name), "free"


def normalize_tools(tools):
    """Map a tool list to ``{name: {param: string?}}``. ``None`` leaves names free.

    An empty list still constrains tags. A schema with ``properties: {}`` allows
    no parameters. Missing properties leave parameter names free.
    """
    if not tools:
        return None
    if isinstance(tools, dict):
        return {str(name): _params(spec) for name, spec in tools.items()}
    out = {}
    for item in tools:
        parsed = _one_tool(item)
        if parsed is not None:
            out[parsed[0]] = parsed[1]
    return out or None


def tools_from_prompt(text):
    """Tool schemas from the rendered system section, or ``None`` when it is absent."""
    if not text:
        return None
    start = text.find(_SCHEMAS)
    if start < 0:
        return None
    body = text[start + len(_SCHEMAS) :]
    end = body.find(_SCHEMAS_END)
    if end >= 0:
        body = body[:end]
    tools = []
    for line in body.split("\n"):
        line = line.strip()
        if not line:
            continue
        tools.append(json.loads(line))
    return normalize_tools(tools)


def dsml_block_failed(text):
    """True when ``text`` opens DSML markup that ``parse_dsml_calls`` does not accept.

    Ordinary prose is false. A later calls block is checked the same way. The
    parser is the one the server ships, so a repair in front of it is the same
    decision this check uses.
    """
    if ("<" + DSML) not in text and ("</" + DSML) not in text and CALLS_START not in text and CALLS_END not in text:
        return False
    cursor = 0
    while True:
        open_at = text.find(CALLS_START, cursor)
        loose = text.find("<" + DSML, cursor)
        close_loose = text.find("</" + DSML, cursor)
        if open_at < 0:
            return loose >= 0 or close_loose >= 0 or CALLS_END in text[cursor:]
        if (0 <= loose < open_at) or (0 <= close_loose < open_at):
            return True
        body = open_at + len(CALLS_START)
        end = text.find(CALLS_END, body)
        if end < 0:
            return True
        try:
            parse_dsml_calls(text[body:end])
        except (ValueError, TypeError, RecursionError):
            return True
        cursor = end + len(CALLS_END)


class DsmlGrammar:
    """Byte-free state machine over one generated reply. ``feed`` is the only mutator.

    ``allows`` copies the state, so a candidate check does not commit a token.
    ``constraining`` is true only at a structural position inside a calls block.
    """

    def __init__(self, tools=None):
        self.tools = tools or None
        self.reset()

    def reset(self):
        self.phase = "out"
        self.alts = ()
        self.got = ""
        self.kind = None
        self.tool = None
        self.param = None
        self.params = None
        self.name = ""
        self.used = set()
        self.invokes = 0
        self.in_block = False
        self.structural = False
        self.failed = False
        self._open_progress = ""
        self._value_progress = ""

    def clone(self):
        other = DsmlGrammar.__new__(DsmlGrammar)
        other.__dict__.update(self.__dict__)
        other.used = set(self.used)
        return other

    def constraining(self):
        return bool(self.in_block and self.structural and not self.failed)

    def feed(self, text):
        if self.failed:
            return False
        for char in text:
            if not self._step(char):
                self.failed = True
                self.structural = False
                return False
        return True

    def allows(self, text):
        if self.failed:
            return False
        return self.clone().feed(text)

    def forced_literal(self):
        """The one legal continuation, or ``None`` when the sampler should choose.

        A gap with a single tag skips the optional newline and returns that tag.
        Several tool or parameter names are not forced.
        """
        if not self.constraining():
            return None
        if self.phase in ("gap", "lit"):
            cands = [alt for alt in self.alts if alt.startswith(self.got)]
            if len(cands) != 1:
                return None
            rest = cands[0][len(self.got) :]
            return rest or None
        if self.phase == "name":
            return self._forced_name()
        return None

    def _forced_name(self):
        options = self._name_options(self.name)
        if options is None or len(options) != 1:
            return None
        return options[0][len(self.name) :] + '"'

    def _name_options(self, prefix):
        if self.kind == "tool":
            if not self.tools:
                return None
            return [name for name in self.tools if name.startswith(prefix)]
        if not isinstance(self.params, dict):
            return None
        return [name for name in self.params if name.startswith(prefix) and name not in self.used]

    def _step(self, char):
        if self.phase == "out":
            return self._step_out(char)
        if self.phase == "value":
            return self._step_value(char)
        if self.phase == "name":
            return self._step_name(char)
        if self.phase == "gap":
            return self._step_literal(char, True)
        if self.phase == "lit":
            return self._step_literal(char, False)
        return False

    def _step_out(self, char):
        self._open_progress = _prefix_suffix(self._open_progress + char, CALLS_OPEN)
        if self._open_progress == CALLS_OPEN:
            self.invokes = 0
            self.tool = None
            self.params = None
            self.used = set()
            self._open_progress = ""
            # An empty calls block does not parse, so the closer waits for one invoke.
            self._gap((INVOKE_OPEN,))
        return True

    def _step_value(self, char):
        # The parameter closer sits at the end of free text, so it is detected
        # here and is not a masked position. A "<" inside the value stays text
        # until the closer actually completes.
        self._value_progress = _prefix_suffix(self._value_progress + char, PARAM_CLOSE)
        if self._value_progress == PARAM_CLOSE:
            self._gap(self._body_alts())
        return True

    def _step_name(self, char):
        if char == '"':
            if not self._name_complete(self.name):
                return False
            return self._close_name()
        if char in "<>\r\n":
            return False
        nxt = self.name + char
        if not self._name_prefix(nxt):
            return False
        self.name = nxt
        return True

    def _name_prefix(self, text):
        if self.kind == "tool":
            if not self.tools:
                return True
            return any(name.startswith(text) for name in self.tools)
        if not isinstance(self.params, dict):
            return True
        return any(name.startswith(text) and name not in self.used for name in self.params)

    def _name_complete(self, text):
        if text == "":
            return False
        if self.kind == "tool":
            if not self.tools:
                return True
            return text in self.tools
        if not isinstance(self.params, dict):
            return True
        return text in self.params and text not in self.used

    def _close_name(self):
        if self.kind == "tool":
            self.tool = self.name
            self.params = "free" if not self.tools else self.tools[self.name]
            self.used = set()
            self.phase = "lit"
            self.got = ""
            self.alts = (">",)
            self.structural = True
            return True
        self.param = self.name
        self.used.add(self.name)
        flags = self._string_alts()
        if not flags:
            return False
        self.phase = "lit"
        self.got = ""
        self.alts = flags
        self.structural = True
        return True

    def _string_alts(self):
        if not isinstance(self.params, dict):
            return (STRING_TRUE, STRING_FALSE)
        flag = self.params.get(self.param)
        if flag is True:
            return (STRING_TRUE,)
        if flag is False:
            return (STRING_FALSE,)
        return (STRING_TRUE, STRING_FALSE)

    def _body_alts(self):
        if self.params == {}:
            return (INVOKE_CLOSE,)
        if not isinstance(self.params, dict):
            return (PARAM_OPEN, INVOKE_CLOSE)
        if self.params and all(name in self.used for name in self.params):
            return (INVOKE_CLOSE,)
        return (PARAM_OPEN, INVOKE_CLOSE)

    def _step_literal(self, char, skip_ws):
        if skip_ws and self.got == "" and char in _WS:
            return True
        nxt = self.got + char
        if not any(alt.startswith(nxt) for alt in self.alts):
            return False
        self.got = nxt
        exact = [alt for alt in self.alts if alt == nxt]
        longer = [alt for alt in self.alts if len(alt) > len(nxt) and alt.startswith(nxt)]
        if exact and not longer:
            return self._finish_alt(exact[0])
        return True

    def _finish_alt(self, alt):
        if alt == INVOKE_OPEN:
            self.phase = "name"
            self.kind = "tool"
            self.name = ""
            self.structural = True
            self.got = ""
            self.alts = ()
            return True
        if alt == PARAM_OPEN:
            self.phase = "name"
            self.kind = "param"
            self.name = ""
            self.structural = True
            self.got = ""
            self.alts = ()
            return True
        if alt == ">":
            self.kind = "body"
            self._gap(self._body_alts())
            return True
        if alt in (STRING_TRUE, STRING_FALSE):
            self.phase = "value"
            self.structural = False
            self._value_progress = ""
            self.got = ""
            self.alts = ()
            return True
        if alt == INVOKE_CLOSE:
            self.invokes += 1
            self.tool = None
            self.param = None
            self.params = None
            self.used = set()
            self.kind = None
            self._gap((INVOKE_OPEN, CALLS_CLOSE))
            return True
        if alt == CALLS_CLOSE:
            self._to_out()
            return True
        return False

    def _gap(self, alts):
        self.phase = "gap"
        self.alts = tuple(alts)
        self.got = ""
        self.structural = True
        self.in_block = True

    def _to_out(self):
        self.phase = "out"
        self.alts = ()
        self.got = ""
        self.kind = None
        self.tool = None
        self.param = None
        self.params = None
        self.name = ""
        self.used = set()
        self.in_block = False
        self.structural = False
        self._open_progress = ""
        self._value_progress = ""
