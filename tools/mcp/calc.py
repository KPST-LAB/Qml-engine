# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
#
# tools/mcp/calc.py — MCP server "calc": primitive calculations for agents.
# From the calculator of the earlier multi-agent tests (silo_h200/spec/compute.py): primitive operations only — the agent
# picks which operation on which data; no operation takes a task name, no expression is evaluated.
# The tool is a pure function of its arguments. References to data ({"source": "inputs" | "records" | "store"})
# are replaced by values before the call (the collaboration layer does that); here every argument is a value:
#   values  a list (numbers, strings or booleans) or, for arithmetic, the operands
#   lists   a list of number lists          maps  a list of {key: count} maps
#   k, low, high, needle — the arguments some operations need
# Result text: {"ok": true, "op": ..., "result": ...} or {"ok": false, "error": ...} (as an error result).

import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qml_mcp_base import ToolError, serve  # noqa: E402

MAX_VALUES = 100000

NUM_REDUCE = ("sum", "count", "max", "min", "mean", "sumsq", "distinct_count", "xor")
LIST_OUT = ("distinct_values", "sorted_desc", "sorted_asc")
NUM_ARG = ("topk", "count_in_range")
# series: positions where a comparison holds; runs of consecutive integers (hours, days, indexes)
SERIES_OPS = ("indexes_where", "runs")
ARITH = ("add", "sub", "mul", "div", "sqrt", "round2")
STR_OPS = ("count_equal", "count_substring", "any_contains", "tally")
LISTS_OPS = ("union_count", "concat_topk", "concat")
MAP_OPS = ("merge_count", "argmax_key")
BOOL_OPS = ("any_true", "all_true")
# tables: a list of rows (objects); fields are column names
TABLE_OPS = ("pluck", "sum_product", "group_sum", "group_count", "filter", "min_by", "max_by", "sort_by")
MAP_GET = ("map_get",)
OPS = NUM_REDUCE + LIST_OUT + NUM_ARG + SERIES_OPS + ARITH + STR_OPS + LISTS_OPS + MAP_OPS + BOOL_OPS + TABLE_OPS + MAP_GET
CMP = {"eq": lambda a, b: a == b, "ne": lambda a, b: a != b, "gt": lambda a, b: a > b, "ge": lambda a, b: a >= b,
       "lt": lambda a, b: a < b, "le": lambda a, b: a <= b, "contains": lambda a, b: str(b) in str(a)}


def _nums(v):
    """
    in:  v — a list whose items are numbers or lists of numbers (a saved value next to the records' values)
    out: the numbers, one level of lists opened
    """
    out = []
    for x in v:
        out.extend(_num(y) for y in x) if isinstance(x, list) else out.append(_num(x))
    return out


def _open(v, leaf):
    """
    in:  v — a list; leaf — true for an item the operation takes as it is
    out: v with every item that is a list of leaves replaced by its items (only when some item is such a list)
    """
    if not any(isinstance(x, list) and x and all(leaf(y) for y in x) and not leaf(x) for x in v):
        return v
    out = []
    for x in v:
        out.extend(x) if isinstance(x, list) and x and all(leaf(y) for y in x) and not leaf(x) else out.append(x)
    return out


def _num(v):
    """
    in:  v — a value
    out: float (bool and non-numbers refused)
    """
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ToolError("numbers expected, got %r" % (v,))
    return float(v)


def _out(x):
    """
    in:  x — a number or a structure
    out: integers as int, other floats rounded to 6 places
    """
    if isinstance(x, float):
        return int(x) if x.is_integer() and abs(x) < 2 ** 53 else round(x, 6)
    if isinstance(x, list):
        return [_out(y) for y in x]
    if isinstance(x, dict):
        return {k: _out(v) for k, v in x.items()}
    return x


def compute(args):
    """
    in:  args — {"op", "values"?, "lists"?, "maps"?, "k"?, "low"?, "high"?, "needle"?}
    out: the result (number, list, map, string or boolean)
    """
    op = args.get("op")
    if op not in OPS:
        raise ToolError("op: one of " + ", ".join(OPS))
    vals = args.get("values")
    lists = args.get("lists")
    maps = args.get("maps")
    # a list of references gives mixed nesting ([the records' maps, one saved map]): open one level where an item is
    # a list of what the operation takes (maps, rows, lists)
    if isinstance(vals, list) and op in MAP_OPS + TABLE_OPS + MAP_GET:
        vals = _open(vals, lambda x: isinstance(x, dict))
    if isinstance(maps, list):
        maps = _open(maps, lambda x: isinstance(x, dict))
    if isinstance(vals, list) and op in LISTS_OPS:
        vals = _open(vals, lambda x: isinstance(x, list) and not any(isinstance(y, list) for y in x))
    # one data argument for every operation: "values" holding lists (or maps) serves the list (map) operations
    if lists is None and op in LISTS_OPS and isinstance(vals, list) and all(isinstance(x, list) for x in vals):
        lists = vals
    if maps is None and op in MAP_OPS and isinstance(vals, list) and all(isinstance(x, dict) for x in vals):
        maps = vals
    if isinstance(vals, dict):
        vals = [vals]                                   # one map (map_get, merge_count, argmax_key)
    for x in (vals, lists, maps):
        if x is not None and (not isinstance(x, list) or len(x) > MAX_VALUES):
            raise ToolError("values / lists / maps: a list of at most %d items" % MAX_VALUES)

    def need_vals():
        if vals is None:
            raise ToolError("%s needs values" % op)
        return vals

    if op in NUM_REDUCE + LIST_OUT + NUM_ARG:
        v = need_vals()
        if op == "count":
            return len(v)
        if op in ("distinct_count", "distinct_values"):
            seen = []
            for x in v:
                if x not in seen:
                    seen.append(x)
            return len(seen) if op == "distinct_count" else seen
        nums = _nums(v)
        if op == "sum":
            return math.fsum(nums)
        if op in ("max", "min", "mean") and not nums:
            raise ToolError("%s of an empty list" % op)
        if op == "max":
            return max(nums)
        if op == "min":
            return min(nums)
        if op == "mean":
            return math.fsum(nums) / len(nums)
        if op == "sumsq":
            return math.fsum(x * x for x in nums)
        if op == "xor":
            r = 0
            for x in nums:
                if not x.is_integer():
                    raise ToolError("xor needs integers")
                r ^= int(x)
            return r
        if op == "sorted_desc":
            return sorted(nums, reverse=True)
        if op == "sorted_asc":
            return sorted(nums)
        if op == "topk":
            k = int(args.get("k") or 0)
            if k < 1:
                raise ToolError("topk needs k >= 1")
            return sorted(nums, reverse=True)[:k]
        if op == "count_in_range":
            if args.get("low") is None or args.get("high") is None:
                raise ToolError("count_in_range needs low and high (both included)")
            lo, hi = _num(args["low"]), _num(args["high"])
            return sum(1 for x in nums if lo <= x <= hi)
    if op in SERIES_OPS:
        nums = _nums(need_vals())
        if op == "indexes_where":
            cmp = args.get("cmp", "gt")
            if cmp not in CMP or args.get("value") is None:
                raise ToolError("indexes_where needs cmp (%s) and value" % ", ".join(CMP))
            return [i for i, x in enumerate(nums) if CMP[cmp](x, _num(args["value"]))]
        k = int(args.get("k") or 1)
        if k < 1 or not all(x.is_integer() for x in nums):
            raise ToolError("runs needs integers in values and k >= 1 (the shortest run)")
        out, start = [], None
        xs = sorted(set(int(x) for x in nums))
        for i, x in enumerate(xs):
            if start is None or x != xs[i - 1] + 1:
                start = x
            if i + 1 == len(xs) or xs[i + 1] != x + 1:
                if x - start + 1 >= k:
                    out.append({"start": start, "end": x, "length": x - start + 1, "reached": start + k - 1})
        return out
    if op in ARITH:
        nums = [_num(x) for x in need_vals()]
        if op == "sqrt":
            if len(nums) != 1 or nums[0] < 0:
                raise ToolError("sqrt needs one value >= 0")
            return math.sqrt(nums[0])
        if op == "round2":
            if len(nums) != 1:
                raise ToolError("round2 needs one value")
            return round(nums[0], 2)
        if len(nums) != 2:
            raise ToolError("%s needs two values [a, b]" % op)
        a, b = nums
        if op == "div" and b == 0:
            raise ToolError("division by zero")
        return {"add": a + b, "sub": a - b, "mul": a * b, "div": a / b if b else 0}[op]
    if op in STR_OPS:
        v = [str(x) for x in need_vals()]
        if op == "tally":
            m = {}
            for x in v:
                m[x] = m.get(x, 0) + 1
            return m
        needle = args.get("needle")
        if not isinstance(needle, str) or not needle:
            raise ToolError("%s needs needle" % op)
        if op == "count_equal":
            return sum(1 for x in v if x == needle)
        if op == "count_substring":
            return sum(x.count(needle) for x in v)
        return any(needle in x for x in v)
    if op in LISTS_OPS:
        if lists is None or not all(isinstance(x, list) for x in lists):
            raise ToolError("%s needs lists (a list of lists)" % op)
        if op == "union_count":
            seen = []
            for l in lists:
                for x in l:
                    if x not in seen:
                        seen.append(x)
            return len(seen)
        if op == "concat":
            return [x for l in lists for x in l]       # any items: lists of rows give one table
        flat = [_num(x) for l in lists for x in l]
        k = int(args.get("k") or 0)
        if k < 1:
            raise ToolError("concat_topk needs k >= 1")
        return sorted(flat, reverse=True)[:k]
    if op in MAP_OPS:
        ms = maps if maps is not None else ([vals[0]] if vals and isinstance(vals[0], dict) else None)
        if ms is None or not all(isinstance(m, dict) for m in ms):
            raise ToolError("%s needs maps (a list of {key: count})" % op)
        merged = {}
        for m in ms:
            for key, c in m.items():
                merged[key] = merged.get(key, 0) + _num(c)
        if op == "merge_count":
            return merged
        if not merged:
            raise ToolError("argmax_key of nothing")
        best = max(merged.values())
        return sorted(k for k, c in merged.items() if c == best)[0]
    if op in TABLE_OPS:
        rows = need_vals()
        if not all(isinstance(r, dict) for r in rows):
            raise ToolError("%s needs a table: values = a list of rows (objects)" % op)

        def col(r, f):
            if f not in r:
                raise ToolError("no column %r (columns: %s)" % (f, ", ".join(rows[0].keys()) if rows else "none"))
            return r[f]
        if op == "pluck":
            return [col(r, args.get("field", "")) for r in rows]
        if op in ("sum_product", "group_sum"):
            fields = args.get("fields") or ([args["field"]] if args.get("field") else None)
            if not fields:
                raise ToolError("%s needs fields (columns multiplied per row; one column = a plain sum)" % op)

            def prod(r):
                v = 1.0
                for f in fields:
                    v *= _num(col(r, f))
                return v
            if op == "sum_product":
                return math.fsum(prod(r) for r in rows)
            key = args.get("key")
            if not key:
                raise ToolError("group_sum needs key (the column to group by)")
            m = {}
            for r in rows:
                k = str(col(r, key))
                m[k] = m.get(k, 0.0) + prod(r)
            return m
        if op == "group_count":
            key = args.get("key")
            if not key:
                raise ToolError("group_count needs key")
            m = {}
            for r in rows:
                k = str(col(r, key))
                m[k] = m.get(k, 0) + 1
            return m
        field = args.get("field")
        if not field:
            raise ToolError("%s needs field" % op)
        if op == "filter":
            cmp = args.get("cmp", "eq")
            if cmp not in CMP or "value" not in args:
                raise ToolError("filter needs cmp (%s) and value" % ", ".join(CMP))
            return [r for r in rows if CMP[cmp](col(r, field), args["value"])]
        if not rows:
            raise ToolError("%s of an empty table" % op)
        if op == "min_by":
            return min(rows, key=lambda r: col(r, field))
        if op == "max_by":
            return max(rows, key=lambda r: col(r, field))
        return sorted(rows, key=lambda r: col(r, field), reverse=bool(args.get("desc")))
    if op == "map_get":
        m = maps[0] if maps else (vals[0] if vals and isinstance(vals[0], dict) else vals if isinstance(vals, dict) else None)
        if not isinstance(m, dict) or args.get("key") is None:
            raise ToolError("map_get needs a map in values and key")
        if str(args["key"]) not in m:
            raise ToolError("no key %r (keys: %s)" % (args["key"], ", ".join(list(m)[:20])))
        return m[str(args["key"])]
    if op in BOOL_OPS:
        v = need_vals()
        if not all(isinstance(x, bool) for x in v):
            raise ToolError("%s needs booleans" % op)
        return any(v) if op == "any_true" else all(v)
    raise ToolError("op not handled: %s" % op)


def tool_compute(args):
    """
    in:  args — as compute
    out: the result as JSON text
    """
    return json.dumps({"ok": True, "op": args.get("op"), "result": _out(compute(args))}, ensure_ascii=False)


SCHEMA = {
    "type": "object",
    "properties": {
        "op": {"enum": list(OPS)},
        "values": {"type": "array", "description": "a list (numbers, strings, booleans; lists for union_count / concat / concat_topk; {key: count} maps for merge_count / argmax_key), or the operands of add/sub/mul/div/sqrt/round2"},
        "lists": {"type": "array", "items": {"type": "array"}, "description": "a list of lists (union_count, concat, concat_topk)"},
        "maps": {"type": "array", "items": {"type": "object"}, "description": "a list of {key: count} maps (merge_count, argmax_key)"},
        "k": {"type": "integer", "minimum": 1, "description": "topk / concat_topk: how many; runs: the shortest run"},
        "low": {"type": "number"},
        "high": {"type": "number"},
        "needle": {"type": "string"},
        "key": {"type": "string", "description": "group_sum / group_count: the column to group by; map_get: the key"},
        "field": {"type": "string", "description": "a column: pluck, filter, min_by, max_by, sort_by"},
        "fields": {"type": "array", "items": {"type": "string"}, "description": "sum_product / group_sum: columns multiplied per row"},
        "cmp": {"enum": ["eq", "ne", "gt", "ge", "lt", "le", "contains"]},
        "value": {"description": "filter / indexes_where: the value compared with"},
        "desc": {"type": "boolean"},
    },
    "required": ["op"],
    "additionalProperties": False,
}

TOOLS = [({"name": "compute",
           "description": "Primitive calculations on values. Lists: sum, count, max, min, mean, sumsq, distinct_count, xor, "
                          "distinct_values, sorted_desc/asc, topk, count_in_range, any_true, all_true. Series: indexes_where (cmp, value: "
                          "the positions where it holds), runs (integers, k: runs of consecutive ones at least k long, each "
                          "with start, end, length and reached = the k-th). Numbers: add/sub/mul/div "
                          "(values [a, b]), sqrt, round2. Text: count_equal, count_substring, any_contains (needle), tally. "
                          "Lists of lists: union_count, concat (any items: the tables of every record give one table), concat_topk. Maps {key: number}: merge_count (adds maps), "
                          "argmax_key, map_get (key). Tables (values = rows): pluck (field), sum_product / group_sum (fields "
                          "multiplied per row; group_sum by key), group_count (key), filter (field, cmp, value), min_by / "
                          "max_by / sort_by (field).",
           "inputSchema": SCHEMA,
           "annotations": {"readOnlyHint": True, "openWorldHint": False, "idempotentHint": True}}, tool_compute)]

if __name__ == "__main__":
    serve("qml-calc", "1.0", TOOLS)
