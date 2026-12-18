from bn_pah_fes.config import Parameters


def test_grid_sizes_follow_overridden_padding_factors() -> None:
    params = Parameters(projection_padding_factor=0.5, q0_padding_factor=2.0)

    assert params.n_grid_surface == 300
    assert params.n_q0 == 750
