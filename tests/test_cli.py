from __future__ import annotations

import unittest

from healthbench_judges.cli import build_parser


class CliImportTests(unittest.TestCase):
    def test_cli_imports_and_build_parser(self) -> None:
        parser = build_parser()
        self.assertEqual(parser.prog, "healthbench-judges")
        help_text = parser.format_help()
        self.assertIn("validate-meta", help_text)
        self.assertIn("compare-judge-modes", help_text)


if __name__ == "__main__":
    unittest.main()
