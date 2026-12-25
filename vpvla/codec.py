"""Frozen dataclasses to JSON and back, and settings by their dotted path. Standard library only.

A field that can hold one of several dataclasses is a variant. Its JSON object names the class in "kind", and only
the settings of that class exist in it. Every error names the setting, and an unknown name also the closest one.
"""

from __future__ import annotations

import json
import math
import types
from collections.abc import Iterator
from dataclasses import MISSING, fields, is_dataclass
from difflib import get_close_matches
from functools import cache
from pathlib import Path
from typing import Any, Literal, Union, get_args, get_origin, get_type_hints


class SpecError(ValueError):
    """What a person asked for cannot be done as written. The message says what to change."""


class _UnknownName(SpecError):
    """Carries the dotted path of a setting that does not exist."""


@cache
def _types(cls: type) -> dict[str, Any]:
    return get_type_hints(cls)


def _options(tp: Any) -> tuple[Any, ...]:
    return get_args(tp) if get_origin(tp) in (Union, types.UnionType) else (tp,)


def _classes(tp: Any) -> dict[str, type]:
    return {option.__name__: option for option in _options(tp) if is_dataclass(option)}


def _join(at: str, name: str) -> str:
    return f"{at}.{name}" if at else name


def _expected(tp: Any) -> str:
    """What a value of this type looks like in a file."""
    names = {bool: "true or false", int: "a whole number", float: "a number", str: "text", Path: "a path"}
    names[type(None)] = "null"
    found = [names[option] for option in _options(tp) if option in names]
    if classes := _classes(tp):
        found.insert(0, "an object" + (f" with kind {' or '.join(classes)}" if len(classes) > 1 else ""))
    for option in _options(tp):
        if get_origin(option) is Literal:
            found.insert(0, "one of " + ", ".join(map(str, get_args(option))))
        elif get_origin(option) in (tuple, dict):
            found.insert(0, {tuple: "a list", dict: "an object"}[get_origin(option)])
    return " or ".join(found)


def _wrong(tp: Any, value: Any, at: str) -> SpecError:
    return SpecError(f"{at or 'the file'} must be {_expected(tp)}, not {json.dumps(value):.100}")


def _choose(tp: Any, value: Any, at: str) -> type:
    """The dataclass that a JSON object stands for."""
    classes = _classes(tp)
    if not isinstance(value, dict) or not classes:
        raise _wrong(tp, value, at)
    if len(classes) == 1 and "kind" not in value:
        return next(iter(classes.values()))
    if str(value.get("kind")) not in classes:
        raise SpecError(f"{_join(at, 'kind')} must be one of {', '.join(classes)}, not {value.get('kind')!r}")
    return classes[value["kind"]]


def _settings(tp: Any, data: Any, at: str = "") -> Iterator[tuple[str, Any, Any]]:
    """The dotted paths that JSON data may set, given the kinds of its objects, each with its type and value now."""
    cls = _choose(tp, data, at)
    for field in fields(cls):
        kind, path = _types(cls)[field.name], _join(at, field.name)
        value = data.get(field.name, None if field.default is MISSING else encode(kind, field.default))
        yield path, kind, value
        if isinstance(value, dict) and _classes(kind):
            yield from _settings(kind, value, path)


def _all_classes(tp: Any) -> dict[str, type]:
    found = _classes(tp)
    for cls in list(found.values()):
        for kind in _types(cls).values():
            found |= _all_classes(kind)
    return found


def _no_such(tp: Any, data: Any, path: str) -> SpecError:
    """The error for a setting that does not exist here, with the closest one that does."""
    at, _, name = path.rpartition(".")
    settings = list(_settings(tp, data))
    for setting, kind, value in settings:
        if value is None and path.startswith(f"{setting}."):  # then no setting of another object is meant
            classes = [*_classes(kind).values()]
            names = ["kind"] if len(classes) > 1 else [f.name for cls in classes for f in fields(cls)]
            whole = ", ".join(f'"{name}": ...' for name in names)
            advice = f"Set the whole object: {setting}='{{{whole}}}'" if names else f"It must be {_expected(kind)}"
            return SpecError(f"There is no {path}, because {setting} is not set. {advice}")
    if name == "kind" and at:
        return SpecError(f"{path} cannot be set alone. Set the whole object: {at}='{{\"kind\": ...}}'")
    known = {setting: setting.rpartition(".")[2] for setting, _, _ in settings}
    owners = [title for title, cls in _all_classes(tp).items() if name in _types(cls)]
    if owners and name not in known.values():
        return SpecError(f"There is no {path} in this run. It is a setting of {' and '.join(owners)}")
    close = {name} if owners else {*get_close_matches(name, known.values(), n=1)}
    if near := [setting for setting, last in known.items() if last in close]:
        return SpecError(f"There is no {path}. Did you mean {get_close_matches(path, near, n=1, cutoff=0)[0]}?")
    beside = [setting for setting in known if setting.rpartition(".")[0] == at] or known
    return SpecError(f"There is no {path}. Known: {', '.join(beside)}")


def encode(tp: Any, value: Any) -> Any:
    if is_dataclass(value):
        data = {f.name: encode(_types(type(value))[f.name], getattr(value, f.name)) for f in fields(value)}
        return {"kind": type(value).__name__, **data} if len(_classes(tp)) > 1 else data
    if isinstance(value, dict):
        return {key: encode(get_args(tp)[1], item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [encode(get_args(tp)[0], item) for item in value]
    return str(value) if isinstance(value, Path) else value


def decode(tp: Any, value: Any, root: Path | None = None, at: str = "file") -> Any:
    """Build `tp` from JSON data. A relative path starts at `root`, and is an error without one."""
    try:
        return _decode(tp, value, root, "")
    except _UnknownName as exc:
        raise SpecError(f"{at}: {_no_such(tp, value, str(exc))}") from None
    except SpecError as exc:
        raise SpecError(f"{at}: {exc}") from None


def _decode(tp: Any, value: Any, root: Path | None, at: str) -> Any:
    options, origin = _options(tp), get_origin(tp)
    if value is None and type(None) in options:
        return None
    if _classes(tp):
        cls = _choose(tp, value, at)
        given = {key: item for key, item in value.items() if key != "kind"}
        if unknown := [name for name in given if name not in {f.name for f in fields(cls)}]:
            raise _UnknownName(_join(at, unknown[0]))
        required = [f.name for f in fields(cls) if f.default is MISSING]
        if missing := [_join(at, name) for name in required if name not in given]:
            raise SpecError(f"{cls.__name__} needs {', '.join(missing)}")
        made = {name: _decode(_types(cls)[name], item, root, _join(at, name)) for name, item in given.items()}
        try:
            return cls(**made)
        except ValueError as exc:
            raise SpecError(_join(at, str(exc))) from exc  # the message starts with the name of the setting
    if len(options) > 1:  # one type or null
        return _decode(next(option for option in options if option is not type(None)), value, root, at)
    if origin is Literal and any(value == option and type(value) is type(option) for option in get_args(tp)):
        return value
    if origin is tuple and isinstance(value, list):
        return tuple(_decode(get_args(tp)[0], item, root, f"{at}[{i}]") for i, item in enumerate(value))
    if origin is dict and isinstance(value, dict):
        return {key: _decode(get_args(tp)[1], item, root, _join(at, key)) for key, item in value.items()}
    if tp is Path and isinstance(value, str) and value:
        path = Path(value).expanduser()
        if root is None and not path.is_absolute():
            raise SpecError(f"{at} must be an absolute path, not {value!r}")
        return path if root is None else root / path
    if tp is float and type(value) in (int, float) and math.isfinite(value):
        return float(value)
    if tp is not float and type(value) is tp:
        return value
    raise _wrong(tp, value, at)


def _from_text(tp: Any, text: str, root: Path, at: str) -> Any:
    """JSON data for a value typed on a command line. The declared type reads it, so the name 001 stays a string."""
    kind = next(option for option in _options(tp) if option is not type(None))
    if text == "null" and kind is not tp:
        return None
    items = get_origin(kind) is tuple
    if items and not text.startswith("["):
        return [_from_text(get_args(kind)[0], item.strip(), root, at) for item in text.split(",")]
    try:
        if items or _classes(tp):
            return json.loads(text)
        if kind is bool:
            return {"true": True, "false": False}[text]
        if kind in (int, float):
            return kind(text)
    except (KeyError, ValueError):
        raise _wrong(tp, text, at) from None
    return str(root / Path(text).expanduser()) if kind is Path and text else text


def override(tp: Any, data: dict[str, Any], assignment: str, root: Path) -> None:
    """Store one `path=value` in JSON data. The caller decodes once, after all of them."""
    path, equals, text = assignment.partition("=")
    if not equals:
        raise SpecError(f"Expected PATH=VALUE, not {assignment!r}")
    if path not in [setting for setting, _, _ in _settings(tp, data)]:
        raise _no_such(tp, data, path)
    kind, node, (*parents, last) = tp, data, path.split(".")
    for name in parents:
        cls = _choose(kind, node, path)
        kind, default = _types(cls)[name], next(f.default for f in fields(cls) if f.name == name)
        node = node.setdefault(name, encode(kind, default))
    kind = _types(_choose(kind, node, path))[last]
    node[last] = _from_text(kind, text, root, path)
    if isinstance(node[last], dict):
        try:
            node[last] = encode(kind, _decode(kind, node[last], root, path))  # its relative paths start at `root` too
        except _UnknownName as exc:
            raise _no_such(tp, data, str(exc)) from None


def flat(value: Any, at: str = "") -> dict[str, Any]:
    """Every setting by its dotted path, as an override names it, with the class of each object as `kind`."""
    if is_dataclass(value):
        value = {"kind": type(value).__name__, **{f.name: getattr(value, f.name) for f in fields(value)}}
    if not isinstance(value, dict):
        return {at: value}
    return {path: v for name, item in value.items() for path, v in flat(item, _join(at, name)).items()}


def differences(old: dict[str, Any], new: dict[str, Any]) -> list[str]:
    """Where two flat settings differ."""
    names = sorted(name for name in old.keys() | new.keys() if old.get(name, "absent") != new.get(name, "absent"))
    return [f"{name} {old.get(name, 'absent')} -> {new.get(name, 'absent')}" for name in names]


def _once(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    names = [name for name, _ in pairs]
    if repeated := [name for name in names if names.count(name) > 1]:
        raise SpecError(f"{repeated[0]} is given twice")
    return dict(pairs)


def read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_once)
    except OSError as exc:
        raise SpecError(f"Cannot read {path}: {exc.strerror}") from exc
    except ValueError as exc:
        raise SpecError(f"{path} is not a valid JSON file: {exc}") from exc


def load(tp: Any, path: Path) -> Any:
    return decode(tp, read_json(path), at=str(path))


def dump(tp: Any, value: Any) -> str:
    return json.dumps(encode(tp, value), indent=2, ensure_ascii=False, allow_nan=False) + "\n"
