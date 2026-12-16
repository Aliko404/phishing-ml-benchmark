"""Default Linux benchmark. Retain explicit --config/--data legacy invocations."""
import sys


def main():
    if any(arg.split("=", 1)[0] in {"--config", "--data"} for arg in sys.argv[1:]):
        from .legacy_main import main as run
    else:
        from .study import main as run
    return run()


if __name__ == "__main__":
    raise SystemExit(main())
