import os, shlex, builtins

imp = [__import__]
recents = []

def i(n, *a, **k):
    try:
        return imp[0](n, *a, **k)
    except ModuleNotFoundError:
        if n not in recents:
            print(f"Cannot find module `{n}`. Will attempt to install.")
            os.system(f"python -m pip install {shlex.quote(n.split(".")[0])}")
            recents.append(n)
        return imp[0](n, *a, **k)

builtins.__import__ = i