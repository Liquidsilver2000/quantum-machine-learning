"""Streamlit smoke and guided quantum experiment tests."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def make_app() -> AppTest:
    return AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=180).run()


def control(app: AppTest, kind: str, key: str):
    return next(item for item in getattr(app, kind) if item.key == key)


def button(app: AppTest, label: str):
    return next(item for item in app.button if item.label == label)


def all_text(app: AppTest) -> str:
    values = []
    for kind in ("markdown", "text", "caption", "info", "success", "subheader", "title"):
        values.extend(str(item.value) for item in getattr(app, kind))
    return "\n".join(values)


def test_default_dashboard_is_populated_without_exceptions():
    app = make_app()
    assert not app.exception
    assert app.title[0].value == "Quantum Machine Learning"
    metrics = [metric.value for metric in app.metric]
    assert metrics[0] == "0.883"
    assert metrics[1] == "0.950"
    assert metrics[2].endswith(" ms")
    assert metrics[3] == "0.889"
    rendered_text = all_text(app).casefold()
    assert "synthetic demonstration" in rendered_text
    assert "educational simulation" in rendered_text
    assert "Fixed samples · seed 42 · 240 records · noise 0.22 · depth 1" in all_text(app)


def test_guided_buttons_open_compare_and_analysis():
    app = make_app()
    button(app, "Open guided experiment").click().run()
    assert app.session_state.workflow == "5 · Compare"
    assert "Guided experiment → one versus three encoding layers" in all_text(app)
    button(app, "Reset everything").click().run()
    button(app, "Inspect states, boundaries, and neighbors").click().run()
    assert app.session_state.workflow == "3 · Analysis"
    assert "Analysis → selected sample, boundaries, and fidelities" in all_text(app)


def test_preparation_reveals_samples_states_and_kernel_checks():
    app = make_app()
    control(app, "radio", "workflow").set_value("2 · Preparation").run()
    assert not app.exception
    assert app.dataframe[0].value.shape[0] == 15
    text = all_text(app)
    assert "Data and numerical checks" in text
    assert "Actual encoded amplitudes" in text
    assert "Modeling assumption: the chosen angle/entangling map" in text


def test_shared_sample_selection_updates_amplitudes_and_neighbors():
    app = make_app()
    control(app, "radio", "workflow").set_value("3 · Analysis").run()
    selector = control(app, "selectbox", "selected_sample")
    chosen = selector.options[-1].split(" · ")[0]
    selector.set_value(chosen).run()
    assert app.session_state.selected_sample == chosen
    assert chosen in all_text(app)
    amplitudes = app.dataframe[0].value
    assert amplitudes["amplitude"].tolist() == ["|00⟩", "|01⟩", "|10⟩", "|11⟩"]
    assert "magnitude_squared" in amplitudes


def test_depth_three_changes_scores_without_changing_fixed_data():
    app = make_app()
    control(app, "slider", "depth").set_value(3).run()
    assert app.session_state.active_seed == 42
    assert app.session_state.active_samples == 240
    metrics = [metric.value for metric in app.metric]
    assert metrics[0] == "0.767"
    assert metrics[1] == "0.950"
    assert metrics[3] == "0.817"


def test_depth_two_also_compares_one_and_three_layers_correctly():
    app = make_app()
    control(app, "slider", "depth").set_value(2).run()
    control(app, "radio", "workflow").set_value("5 · Compare").run()
    assert not app.exception
    scenarios = app.dataframe[0].value
    assert len(scenarios) == 4
    assert set(scenarios.loc[scenarios["Depth"] != "—", "Depth"]) == {"1", "2", "3"}


def test_evaluation_contains_cv_confusion_and_numerical_diagnostics():
    app = make_app()
    control(app, "radio", "workflow").set_value("4 · Evaluation").run()
    assert not app.exception
    scenarios = app.dataframe[0].value
    assert len(scenarios) == 3
    text = all_text(app)
    assert "Fidelity confusion matrix" in text
    assert "Classical RBF confusion matrix" in text
    assert "A case where the method performs poorly" in text
    assert "Numerical diagnostics" in text


def test_compare_and_export_filter_use_current_predictions():
    app = make_app()
    control(app, "radio", "workflow").set_value("5 · Compare").run()
    assert "**60 test samples** ready to export" in all_text(app)
    control(app, "selectbox", "result_filter").set_value("Quantum errors").run()
    assert "**7 test samples** ready to export" in all_text(app)
    assert "No settings changed" in all_text(app)


def test_data_changes_only_after_explicit_generation():
    app = make_app()
    control(app, "number_input", "seed_input").set_value(43).run()
    assert app.session_state.active_seed == 42
    control(app, "selectbox", "samples_input").set_value(180).run()
    control(app, "selectbox", "noise_input").set_value(0.35).run()
    assert app.session_state.active_samples == 240
    assert app.session_state.active_noise == 0.22
    button(app, "Generate fixed sample").click().run()
    assert app.session_state.active_seed == 43
    assert app.session_state.active_samples == 180
    assert app.session_state.active_noise == 0.35
    assert "Fixed samples · seed 43 · 180 records · noise 0.35" in all_text(app)


def test_one_click_default_and_full_reset_restore_controls_and_scores():
    app = make_app()
    control(app, "slider", "depth").set_value(3).run()
    control(app, "number_input", "seed_input").set_value(7).run()
    button(app, "Generate fixed sample").click().run()
    button(app, "One-click default scenario").click().run()
    assert app.session_state.active_seed == 42
    assert app.session_state.active_samples == 240
    assert app.session_state.active_noise == 0.22
    assert app.session_state.depth == 1
    assert app.session_state.workflow == "5 · Compare"
    button(app, "Reset everything").click().run()
    assert app.session_state.workflow == "1 · Inputs"
    assert app.metric[0].value == "0.883"


def test_case_study_dialog_opens_and_explicit_close_updates_state():
    app = make_app()
    button(app, "View Case Study").click().run()
    assert app.session_state.show_case is True
    text = all_text(app)
    assert "Executive summary" in text
    assert "Measured results" in text
    assert "Guided experiment" in text
    button(app, "Close case study").click().run()
    assert app.session_state.show_case is False
    assert not app.exception
