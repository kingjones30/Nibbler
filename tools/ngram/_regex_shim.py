"""Stdlib-only stand-in for the third-party `regex` module, just enough for
tools/ref/tokenizer_ref.py (which this task must use verbatim): `compile`
with the `\\p{L}`, `\\p{M}`, `\\p{N}` Unicode properties used by its
pre-split pattern, `finditer`, and `escape`.

Only `\\p{L}` (Letter = Lu Ll Lt Lm Lo), `\\p{M}` (Mark = Mn Mc Me) and
`\\p{N}` (Number = Nd Nl No) are translated; anything else raises. Ranges
are built from `unicodedata.category`, which is the definition of those
Unicode General_Category properties, so the classes match exactly.
"""

import re
import unicodedata

_PROP_CATS = {
    "L": ("Lu", "Ll", "Lt", "Lm", "Lo"),
    "M": ("Mn", "Mc", "Me"),
    "N": ("Nd", "Nl", "No"),
}


def _prop_ranges(prop):
    """The characters of the property as raw class content (no brackets)."""
    cats = _PROP_CATS.get(prop)
    if cats is None:
        raise ValueError("unsupported property \\p{%s}" % prop)
    cats = set(cats)
    out = []
    start = prev = None
    for cp in range(0x110000):
        if unicodedata.category(chr(cp)) in cats:
            if start is None:
                start = prev = cp
            elif cp == prev + 1:
                prev = cp
            else:
                out.append((start, prev))
                start = prev = cp
    if start is not None:
        out.append((start, prev))
    # No endpoint is a regex-class metacharacter ([ ] \ ^ -), so this text
    # is safe to inline inside another [...] as well as to wrap in one.
    return "".join(
        "\\U%08x" % a if a == b else "\\U%08x-\\U%08x" % (a, b) for a, b in out
    )


def _translate(pattern):
    # A [...] class cannot hold another [...] textually (re reads the
    # inner [ as a literal and closes the class at the inner ]), so expand
    # \p{X} to bare ranges inside a class and to a [...] class outside one.
    res = []
    i = 0
    in_class = False
    while i < len(pattern):
        ch = pattern[i]
        if ch == "\\" and i + 1 < len(pattern):
            if pattern[i + 1] == "p" and i + 2 < len(pattern):
                if pattern[i + 2] == "{":
                    j = pattern.index("}", i)
                    prop = pattern[i + 3 : j]
                    i = j + 1
                else:
                    prop = pattern[i + 2]
                    i += 3
                ranges = _prop_ranges(prop)
                res.append(ranges if in_class else "[" + ranges + "]")
                continue
            res.append(pattern[i : i + 2])  # an escape: copy whole, brackets
            i += 2                          # inside it stay literal
            continue
        if ch == "[":
            in_class = True
        elif ch == "]":
            in_class = False
        res.append(ch)
        i += 1
    return "".join(res)


def compile(pattern, flags=0):  # noqa: A001 - same name as the wrapped API
    return re.compile(_translate(pattern), flags)


def escape(text):
    return re.escape(text)
