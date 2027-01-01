"""Check API documentation against Python definitions without importing optional backends."""
import ast
import doctest
from pathlib import Path
import re
import unittest


SOURCE = Path(__file__).resolve().parents[1] / "src" / "polystat"
FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
FIELD = re.compile(r"^\*{0,2}(\w+) : [^\n]+\n    \S", re.MULTILINE)


def definitions():
    """Yield the file and syntax node for each function, method or class, including nested helpers."""
    for path in sorted(SOURCE.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, (*FUNCTIONS, ast.ClassDef)):
                yield path, node


def declared_fields(node):
    """List explicit arguments, decorator-provided lazy switches and annotated result fields."""
    if isinstance(node, ast.ClassDef):
        return {field.target.id for field in node.body
                if isinstance(field, ast.AnnAssign) and isinstance(field.target, ast.Name)}
    args = node.args
    names = {param.arg for param in (*args.posonlyargs, *args.args, args.vararg, *args.kwonlyargs, args.kwarg)
             if param and param.arg not in {"self", "cls"}}
    if any(isinstance(decorator, ast.Name) and decorator.id in {"lazy_option", "_native_option"}
           for decorator in node.decorator_list):
        names.add("lazy")
    return names


class DocumentationTests(unittest.TestCase):
    """Detect missing descriptions, obsolete parameter names and broken local examples."""

    def test_documented_fields_match_declarations(self):
        """Check each typed field has an indented explanation and matches a declared role."""
        for path, node in definitions():
            with self.subTest(file=path.name, line=node.lineno, name=node.name):
                doc = ast.get_docstring(node)
                self.assertTrue(doc and doc.splitlines()[0].strip())
                fields = declared_fields(node)
                documented = set(FIELD.findall(doc))
                if isinstance(node, ast.ClassDef):
                    self.assertLessEqual(fields, documented)
                    init = next((fn for fn in node.body if isinstance(fn, FUNCTIONS)
                                 and fn.name == "__init__"), None)
                    if init is not None:
                        self.assertLessEqual(declared_fields(init), documented)
                else:
                    self.assertEqual(documented, fields)

    def test_offline_examples(self):
        """Run self-contained examples, with a fresh namespace per docstring."""
        parser = doctest.DocTestParser()
        runner = doctest.DocTestRunner()
        for path, node in definitions():
            doc = ast.get_docstring(node) or ""
            if ">>>" in doc:
                example = parser.get_doctest(doc, {}, node.name, str(path), node.body[0].lineno - 1)
                runner.run(example)
        results = runner.summarize()
        self.assertGreater(results.attempted, 0)
        self.assertEqual(results.failed, 0)
