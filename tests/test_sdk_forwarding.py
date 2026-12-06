"""Static check: every SDK forwarding call names arguments its engine method takes."""
import ast, inspect, sys

src = open('gsblender/agent_interface/python_sdk.py').read()
cls = next(n for n in ast.parse(src).body if isinstance(n, ast.ClassDef) and n.name == 'GSBlender')


def test_the_sdk_forwards_keywords_the_engines_accept():
    import tempfile
    from gsblender.agent_interface.python_sdk import GSBlender

    sdk = GSBlender(workdir=tempfile.mkdtemp())
    problems = []
    for fn in cls.body:
        if not isinstance(fn, ast.FunctionDef) or fn.name.startswith('_'):
            continue
        calls = []
        for node in ast.walk(fn):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                chain = []
                v = node.func.value
                while isinstance(v, ast.Attribute):
                    chain.append(v.attr)
                    v = v.value
                if isinstance(v, ast.Name) and v.id == 'self' and chain and chain[-1] == 'session':
                    calls.append((list(reversed(chain)), node))
        for chain, node in calls:
            if len(chain) < 3:
                continue  # session.<method>(...) itself
            engine = sdk
            for attr in chain[:-1]:
                engine = getattr(engine, attr, None)
                if engine is None:
                    break
            if engine is None:
                problems.append(f"{fn.name}: cannot resolve session.{'.'.join(chain[1:-1])}")
                continue
            target = getattr(engine, chain[-1], None)
            if target is None:
                problems.append(f"{fn.name}: {type(engine).__name__} has no {chain[-1]!r}")
                continue
            try:
                params = list(inspect.signature(target).parameters.values())
            except (TypeError, ValueError):
                continue
            names = {p.name for p in params if p.name != 'self'}
            has_kw = any(p.kind == p.VAR_KEYWORD for p in params)
            for k in node.keywords:
                if k.arg and k.arg not in names and not has_kw:
                    problems.append(f"{fn.name}: {type(engine).__name__}.{chain[-1]} has no keyword {k.arg!r}")
    assert not problems, problems
