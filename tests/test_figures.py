import json
import shutil
from pathlib import Path

from bleedtracker.__main__ import main
from bleedtracker.figures import draw_all, draw_deployments, draw_queue_length, month_label, signed

RESULTS_FILE = Path(__file__).parents[1] / "reports" / "results.json"
UPGRADES_FILE = RESULTS_FILE.parent / "upgrades.json"


def results() -> dict:
    return json.loads(RESULTS_FILE.read_text(encoding="utf-8"))


def upgrades() -> dict:
    return json.loads(UPGRADES_FILE.read_text(encoding="utf-8"))


def texts(fig) -> list[str]:
    return [t.get_text() for t in fig.texts] + [t.get_text() for ax in fig.axes for t in ax.texts]


def test_signed_numbers_use_a_minus_sign():
    assert signed(65.6) == "+65.6"
    assert signed(-4.1) == "−4.1"


def test_month_label():
    assert month_label("sealed 2026-05 to 2026-06") == "2026-05 to 06"


def test_the_shadow_interval_in_the_text_comes_from_the_results():
    words = texts(draw_queue_length(results()))
    assert "Mean +18.1 points. The 90% interval from −4.1 to +47.6 includes zero." in words


def test_every_rule_margin_is_labeled_on_figure_1():
    words = texts(draw_deployments(results()))
    for row in results()["deployments"][1:]:
        assert signed(row["margin_points"]) in words


def test_every_figure_is_drawn_as_png_and_svg(tmp_path):
    written = draw_all(results(), tmp_path, upgrades())
    assert sorted(p.name for p in written) == [
        "figure_1_deployments.png",
        "figure_1_deployments.svg",
        "figure_2_queue_length.png",
        "figure_2_queue_length.svg",
        "figure_3_queue.png",
        "figure_3_queue.svg",
        "figure_4_upgrades.png",
        "figure_4_upgrades.svg",
    ]


def test_the_upgrades_file_alone_draws_figure_4(tmp_path):
    written = draw_all(None, tmp_path, upgrades())
    assert sorted(p.name for p in written) == ["figure_4_upgrades.png", "figure_4_upgrades.svg"]


def test_a_redraw_gives_the_same_files(tmp_path):
    first = draw_all(results(), tmp_path / "first", upgrades())
    second = draw_all(results(), tmp_path / "second", upgrades())
    for a, b in zip(first, second, strict=True):
        assert a.read_bytes() == b.read_bytes(), a.name


def test_figures_command_needs_a_results_file(tmp_path):
    assert main(["figures", "--reports", str(tmp_path)]) == 2


def test_figures_command_redraws_from_the_results_file(tmp_path):
    shutil.copy(RESULTS_FILE, tmp_path / "results.json")
    assert main(["figures", "--reports", str(tmp_path)]) == 0
    assert len(list((tmp_path / "figures").iterdir())) == 6


def test_figures_command_adds_figure_4_when_the_upgrades_file_is_there(tmp_path):
    shutil.copy(RESULTS_FILE, tmp_path / "results.json")
    shutil.copy(UPGRADES_FILE, tmp_path / "upgrades.json")
    assert main(["figures", "--reports", str(tmp_path)]) == 0
    assert len(list((tmp_path / "figures").iterdir())) == 8
