"""检查 notebook 的语法和项目路径，无需数据、训练或已保存的权重。"""

import ast
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from workspace.functions.config import paths


class NotebookTests(unittest.TestCase):
    def test_notebook_import_paths(self):
        scripts = paths.WORKSPACE / "scripts"
        notebooks = list(scripts.glob("*.ipynb"))
        self.assertTrue(notebooks)
        for notebook in notebooks:
            doc = json.loads(notebook.read_text(encoding="utf-8"))
            source = "\n".join("".join(c["source"]) for c in doc["cells"] if c["cell_type"] == "code")
            with self.subTest(notebook=notebook.name):
                compile(source, str(notebook), "exec")
                self.assertNotRegex(source, r"[A-Za-z]:[\\/]|/Users/|/home/")
                # 只执行定位根目录的表达式，避免运行训练或访问模型产物。
                root = next(s for s in ast.parse(source).body if isinstance(s, ast.Assign)
                            and any(isinstance(t, ast.Name) and t.id == "ROOT" for t in s.targets))
                expression = compile(ast.Expression(root.value), str(notebook), "eval")
                for cwd in (paths.PROJECT_ROOT, paths.WORKSPACE, scripts):
                    with patch.object(Path, "cwd", return_value=cwd):
                        self.assertEqual(eval(expression, {"Path": Path}), paths.PROJECT_ROOT)
