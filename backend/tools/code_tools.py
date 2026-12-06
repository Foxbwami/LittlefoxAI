import ast


def is_code_safe(code):
    if not code:
        return False, "Empty code."
    if len(code) > 2000:
        return False, "Code too long."
    return True, ""


def validate_python_syntax(code):
    try:
        ast.parse(code)
        return True, ""
    except SyntaxError as exc:
        return False, f"SyntaxError: {exc.msg} (line {exc.lineno})"


def execute_python(code, timeout=4):
    # Deliberately fail closed. A subprocess plus a token blacklist is not a sandbox.
    return {
        "stdout": "",
        "stderr": "Execution disabled: no isolated execution sandbox is configured.",
        "returncode": 1,
    }
