from bn_pah_fes.cli import choose_parameters, choose_theory


def test_choose_theory_defaults_to_eom_ccsdft():
    assert (
        choose_theory(input_fn=lambda prompt: "", output_fn=lambda line: None)
        == "eom-ccsdft"
    )


def test_choose_theory_reprompts_and_selects_exactly_one():
    responses = iter(["0", "2,3", "8", "3"])
    output = []
    assert (
        choose_theory(input_fn=lambda prompt: next(responses), output_fn=output.append)
        == "ADC2"
    )
    assert sum(line.startswith("Invalid choice:") for line in output) == 3
    assert any("data/ADC2" in line for line in output)


def test_choose_theory_displays_nested_tddft_paths():
    output = []
    choose_theory(input_fn=lambda prompt: "", output_fn=output.append)
    for functional in ("PBE0", "revM11", "SCAN"):
        assert any(f"data/TDDFT/{functional}" in line for line in output)


def test_choose_parameters_defaults_to_harmonic():
    output = []
    parameter_sets = choose_parameters(
        input_fn=lambda prompt: "", output_fn=output.append
    )

    assert len(parameter_sets) == 1
    assert parameter_sets[0].model == "harmonic"
    assert parameter_sets[0].initialization == "default"
    assert output[-3:] == [
        "Selected model: harmonic",
        "Initialization: default",
        "Fit padding factor: 1.0",
    ]


def test_choose_parameters_allows_multiple_models_and_initialization():
    responses = iter(["2,5", "2"])
    output = []
    parameter_sets = choose_parameters(
        input_fn=lambda prompt: next(responses), output_fn=output.append
    )

    assert [params.model for params in parameter_sets] == [
        "cubic",
        "squared_quadratic_plus_cubic",
    ]
    assert [params.initialization for params in parameter_sets] == [
        "default",
        "squared_quadratic_fit",
    ]


def test_choose_parameters_reprompts_after_invalid_or_duplicate_selection():
    responses = iter(["0", "2,2", "2,3"])
    output = []
    parameter_sets = choose_parameters(
        input_fn=lambda prompt: next(responses), output_fn=output.append
    )

    assert [params.model for params in parameter_sets] == ["cubic", "squared_quadratic"]
    assert (
        "Invalid choices: '0'. Enter distinct numbers from 1 to 5, separated by commas."
        in output
    )
    assert (
        "Invalid choices: '2,2'. Enter distinct numbers from 1 to 5, separated by commas."
        in output
    )
