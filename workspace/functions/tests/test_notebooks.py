"""检查 notebook 的语法和项目路径，无需数据、训练或已保存的权重。"""

import ast
import json
import re
import unittest
from pathlib import Path
from unittest.mock import patch

from workspace.functions.config import paths


class NotebookTests(unittest.TestCase):
    def test_notebook_import_paths(self):
        scripts = paths.WORKSPACE / "scripts"
        notebooks = sorted(path for path in scripts.rglob("*.ipynb")
                           if ".ipynb_checkpoints" not in path.relative_to(scripts).parts)
        self.assertTrue(notebooks)
        for notebook in notebooks:
            doc = json.loads(notebook.read_text(encoding="utf-8"))
            source = "\n".join("".join(c["source"]) for c in doc["cells"] if c["cell_type"] == "code")
            with self.subTest(notebook=notebook.relative_to(scripts)):
                compile(source, str(notebook), "exec")
                self.assertNotRegex(source, r"[A-Za-z]:[\\/]|/Users/|/home/")
                # 只执行定位根目录的表达式，避免运行训练或访问模型产物。
                root = next(s for s in ast.parse(source).body if isinstance(s, ast.Assign)
                            and any(isinstance(t, ast.Name) and t.id == "ROOT" for t in s.targets))
                expression = compile(ast.Expression(root.value), str(notebook), "eval")
                for cwd in dict.fromkeys((paths.PROJECT_ROOT, paths.WORKSPACE, scripts, notebook.parent)):
                    with self.subTest(cwd=cwd), patch.object(Path, "cwd", return_value=cwd):
                        self.assertEqual(eval(expression, {"Path": Path}), paths.PROJECT_ROOT)

    def test_project_documentation_files(self):
        readme = paths.PROJECT_ROOT / "README.md"
        scripts = paths.WORKSPACE / "scripts"
        models = paths.PROJECT_ROOT / "models_reports.md"
        for doc, other in ((readme, models), (models, readme)):
            links = re.findall(r"\]\(([^)\s]+)\)", doc.read_text(encoding="utf-8"))
            targets = {(doc.parent / link.split("#", 1)[0]).resolve()
                       for link in links if not link.startswith(("https://", "http://", "#"))}
            self.assertIn(other.resolve(), targets)
            for target in sorted(targets):
                with self.subTest(doc=doc.name, target=target):
                    self.assertTrue(target.exists())

        report = models.read_text(encoding="utf-8")
        notebooks = {path.stem for path in scripts.glob("*/*.ipynb")
                     if ".ipynb_checkpoints" not in path.relative_to(scripts).parts}
        model_section = report.split("## 模型与特征", 1)[1].split("### ", 1)[0]
        listed = set(re.findall(r"^\| `([^`]+)` \|", model_section, flags=re.MULTILINE))
        self.assertEqual(listed, notebooks)
