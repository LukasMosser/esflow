"""A parameterized Rumbal JSON case, with history and predictions kept separate."""

from copy import deepcopy
from math import isfinite

from .runner import rumbal


def _token(obj, token):
    token = token.replace("~1", "/").replace("~0", "~")
    if isinstance(obj, list):
        if not token.isascii() or not token.isdecimal() or token != str(int(token)):
            raise ValueError("invalid list index")
        return int(token)
    return token


def _locate(obj, path):
    if not path.startswith("/"):
        raise ValueError("expected nonempty JSON Pointer")
    parts = path.split("/")[1:]
    for part in parts[:-1]:
        obj = obj[_token(obj, part)]
    key = _token(obj, parts[-1])
    value = obj[key]
    if type(value) not in (float, int) or not isfinite(value):
        raise ValueError(f"{path} does not select a finite numeric value")
    return obj, key


def read(obj, path):
    parent, key = _locate(obj, path)
    return parent[key]


class Rumbal:
    """Batch adapter for standalone cases. Paths refer to SI model/report values."""

    def __init__(self, runner, binary, model, paths, decode=None):
        if runner.backend != "cpu":
            raise ValueError("standalone Rumbal uses CPU")
        self.runner = runner
        self.binary = binary
        self.template = deepcopy(model)
        self.paths = tuple(paths)
        self.decode = decode or (lambda row: row)
        if not self.paths or len(set(self.paths)) != len(self.paths):
            raise ValueError("invalid parameter paths")
        for p in self.paths:
            _locate(model, p)

    def predict(self, models, outputs):
        outputs = tuple(outputs)
        if not outputs:
            raise ValueError("need report paths")

        def eval_one(i, row, env):
            case = deepcopy(self.template)
            for path, v in zip(self.paths, self.decode(row), strict=True):
                parent, key = _locate(case, path)
                parent[key] = v
            report = rumbal(self.binary, case, env)
            return [read(report, k) for k in outputs]

        return self.runner.map(eval_one, models)
