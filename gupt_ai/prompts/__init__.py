from pathlib import Path


def load_prompt(name: str) -> str:
    # Only internal, fixed prompt names are passed here.
    return (Path(__file__).parent / (name + ".md")).read_text(encoding="utf-8")
