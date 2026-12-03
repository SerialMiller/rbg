"""Tests for script auditing and the data-quality false-positive fixes."""

from __future__ import annotations

import json
import textwrap

import pandas as pd
import pytest

from rbg.checks.data_quality import check_data_quality
from rbg.checks.reproducibility import check_reproducibility
from rbg.parsers.dataset import profile_dataset
from rbg.parsers.notebook import parse_notebook
from rbg.parsers.script import parse_script


@pytest.fixture
def script(tmp_path):
    def _write(source: str):
        p = tmp_path / "analysis.py"
        p.write_text(textwrap.dedent(source))
        return p

    return _write


class TestScriptParsing:
    def test_segments_into_cells(self, script):
        nb = parse_script(
            script(
                """
                import numpy as np

                def fit():
                    return 1

                class Model:
                    pass

                result = fit()
                """
            )
        )
        assert nb.source_kind == "script"
        assert nb.language == "python"
        scopes = [c.scope for c in nb.code_cells]
        assert "definition" in scopes and "module" in scopes

    def test_line_offsets_point_at_real_file_lines(self, script):
        path = script(
            """
            import numpy as np

            from sklearn.ensemble import RandomForestClassifier

            model = RandomForestClassifier()
            """
        )
        nb = parse_script(path)
        finding = check_reproducibility(nb).seed_findings[0]
        real_line = path.read_text().split("\n")[finding.line_number - 1]
        assert "RandomForestClassifier()" in real_line

    def test_syntax_error_still_parses(self, script):
        nb = parse_script(script("def broken(:\n    pass\n"))
        assert len(nb.code_cells) == 1

    def test_empty_file(self, script):
        assert parse_script(script("")).code_cells == []


class TestScriptSpecificChecks:
    def test_execution_order_checks_are_skipped(self, script):
        """A script has no execution counts and runs top to bottom."""
        nb = parse_script(script("x = 1\ny = 2\n"))
        assert check_reproducibility(nb).execution_findings == []

    def test_seeds_still_flagged_in_scripts(self, script):
        nb = parse_script(
            script(
                """
                from sklearn.model_selection import train_test_split

                a, b, c, d = train_test_split(X, y)
                """
            )
        )
        names = {f.function_name for f in check_reproducibility(nb).seed_findings}
        assert "train_test_split" in names

    def test_seeded_call_is_not_flagged(self, script):
        nb = parse_script(
            script(
                """
                from sklearn.model_selection import train_test_split

                a, b, c, d = train_test_split(X, y, random_state=0)
                """
            )
        )
        assert check_reproducibility(nb).seed_findings == []

    def test_overwrites_scoped_to_module_level(self, script):
        """Reassigning `model` in two functions is scoping, not state pollution."""
        nb = parse_script(
            script(
                """
                def a():
                    model = 1
                    return model

                def b():
                    model = 2
                    return model
                """
            )
        )
        assert check_reproducibility(nb).overwrite_findings == []

    def test_module_level_overwrites_still_flagged(self, script):
        nb = parse_script(script("model = 1\nprint(model)\nmodel = 2\n"))
        assert len(check_reproducibility(nb).overwrite_findings) >= 1


class TestDefaultRngIsSeeded:
    def test_seeded_default_rng_not_flagged(self, script):
        """np.random.default_rng(seed) passes its seed positionally."""
        nb = parse_script(script("import numpy as np\nrng = np.random.default_rng(42)\n"))
        assert check_reproducibility(nb).seed_findings == []

    def test_unseeded_default_rng_is_flagged(self, script):
        nb = parse_script(script("import numpy as np\nrng = np.random.default_rng()\n"))
        assert len(check_reproducibility(nb).seed_findings) == 1

    def test_legacy_global_still_flagged(self, script):
        nb = parse_script(script("import numpy as np\nx = np.random.rand(10)\n"))
        assert len(check_reproducibility(nb).seed_findings) == 1


@pytest.fixture
def csv(tmp_path):
    def _write(frame: pd.DataFrame):
        p = tmp_path / "data.csv"
        frame.to_csv(p, index=False)
        return p

    return _write


class TestFloorSubstitutionGuard:
    def test_binary_column_is_not_a_floor_substitution(self, csv):
        """Zero is a level of a binary indicator, not a censored measurement."""
        frame = pd.DataFrame({"sex": [0] * 60 + [1] * 40})
        profile = profile_dataset(csv(frame))
        assert profile.get_column("sex").suspected_floor is None

    def test_continuous_floor_still_detected(self, csv):
        lod = 10.60660172  # sqrt(112.5), a real LOD substitution convention
        frame = pd.DataFrame({"lpa_conc": [lod] * 50 + list(range(20, 70))})
        profile = profile_dataset(csv(frame))
        assert profile.get_column("lpa_conc").suspected_floor == pytest.approx(lod)


class TestSchemaOverride:
    def test_declared_log_column_is_exempt_from_negatives(self, csv, tmp_path):
        frame = pd.DataFrame({"crp": [-3.5, -1.0, 0.5, 2.2, 1.7] * 20})
        path = csv(frame)

        flagged = profile_dataset(path)
        assert any(c == "crp" for c, _ in flagged.impossible_negatives)

        schema = {"already_log_transformed": ["crp"]}
        exempt = profile_dataset(path, schema=schema)
        assert not any(c == "crp" for c, _ in exempt.impossible_negatives)

    def test_schema_round_trips_as_json(self, tmp_path):
        p = tmp_path / "schema.json"
        p.write_text(json.dumps({"already_log_transformed": ["crp", "lpa"]}))
        assert json.loads(p.read_text())["already_log_transformed"] == ["crp", "lpa"]

    def test_declared_binary_exempt_from_floor(self, csv):
        frame = pd.DataFrame({"score": [0] * 40 + list(range(1, 61))})
        path = csv(frame)
        assert profile_dataset(path).get_column("score").suspected_floor is not None
        exempt = profile_dataset(path, schema={"binary_indicators": ["score"]})
        assert exempt.get_column("score").suspected_floor is None


class TestNotebookPathUnchanged:
    def test_notebook_defaults_preserved(self, tmp_path):
        nb_json = {
            "cells": [
                {
                    "cell_type": "code",
                    "source": ["x = 1\n"],
                    "outputs": [],
                    "execution_count": 1,
                }
            ],
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python"}},
        }
        p = tmp_path / "nb.ipynb"
        p.write_text(json.dumps(nb_json))
        nb = parse_notebook(p)
        assert nb.source_kind == "notebook"
        assert nb.code_cells[0].line_offset == 0
        assert nb.code_cells[0].scope == "module"
