python3 -c '
import ast, os

INCLUDE_DIRS = ("rendering", "stage2", "training")
EXCLUDE_DIRS = {"backups", "checkpoints", "checkpoints_ft", "logs", "outputs", ".tmp", "__pycache__"}

def strip_py(src):
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)):
            if node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant) and isinstance(node.body[0].value.value, str):
                node.body.pop(0)
    return "\n".join(l for l in ast.unparse(tree).splitlines() if l.strip())

out = []
for base in INCLUDE_DIRS:
    for root, dirs, files in os.walk(base):
        dirs[:] = [d for d in sorted(dirs) if d not in EXCLUDE_DIRS]
        for f in sorted(files):
            if f.endswith(".py"):
                p = os.path.join(root, f)
                with open(p, "r", encoding="utf-8") as fh:
                    out.append(f"### FILE: {p}\n{strip_py(fh.read())}\n")

open("debug_bundle.txt", "w", encoding="utf-8").write("\n".join(out))
print(f"Wrote debug_bundle.txt ({len(out)} files, ~{sum(len(x) for x in out)//4:,} est. tokens)")
'
