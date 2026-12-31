import importlib.util
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
UTILS_PATH = (
    REPO_ROOT
    / "examples"
    / "gw_examples"
    / "data_examples"
    / "Cluster_runs_and_utils"
    / "submission_sine_gaussian_utils.py"
)


def load_submission_sine_gaussian_utils_module():
    spec = importlib.util.spec_from_file_location(
        "submission_sine_gaussian_utils_test_module",
        UTILS_PATH,
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
        return module
    finally:
        sys.modules.pop("submission_sine_gaussian_utils_test_module", None)


def replace_line(text: str, key: str, value: str) -> str:
    lines = text.splitlines()
    prefix = f"{key}="
    for index, line in enumerate(lines):
        if line.startswith(prefix):
            lines[index] = f"{key}={value}"
            return "\n".join(lines) + "\n"
    raise ValueError(f"Unable to find config key {key!r}")


@pytest.mark.parametrize(
    ("total_components", "mode", "uplift_names"),
    [
        (0, "none", []),
        (1, "coherent", ["ONE"]),
        (1, "incoherent", ["ONE"]),
        (2, "coherent", ["MULTI"]),
        (3, "incoherent", ["MULTI"]),
        (1, "coherent-independent", ["ONE", "COHERENT_INDEPENDENT"]),
        (3, "coherent-independent", ["MULTI", "COHERENT_INDEPENDENT"]),
    ],
)
def test_effective_nlive_adds_sine_gaussian_uplifts(
    total_components, mode, uplift_names
):
    module = load_submission_sine_gaussian_utils_module()
    uplifts = dict(
        ONE=module.NLIVE_ONE_SINE_GAUSSIAN_UPLIFT,
        MULTI=module.NLIVE_MULTI_SINE_GAUSSIAN_UPLIFT,
        COHERENT_INDEPENDENT=module.NLIVE_COHERENT_INDEPENDENT_UPLIFT,
    )
    config = module.SineGaussianConfiguration(
        total_components=total_components, mode=mode
    )

    assert module.effective_nlive(2000, config) == 2000 + sum(
        uplifts[name] for name in uplift_names
    )


@pytest.mark.parametrize("distance_marginalization,lookup", [(False, "old.npz"), (True, "old.npz"), (True, None)])
def test_sine_gaussian_submission_settings(distance_marginalization, lookup):
    module = load_submission_sine_gaussian_utils_module()
    config = module.SineGaussianConfiguration(total_components=1, mode="coherent")
    ini_text = "\n".join(
        [
            "frequency-domain-source-model=lal_binary_black_hole",
            "conversion-function=None",
            "generation-function=bilby.gw.conversion.generate_all_bbh_parameters",
            "distance-marginalization=True",
            "likelihood-type=bilby.gw.likelihood.GravitationalWaveTransient",
        ]
    ) + "\n"
    if lookup is not None:
        ini_text += f"distance-marginalization-lookup-table={lookup}\n"

    rendered = module.apply_sine_gaussian_waveform_settings(
        ini_text,
        config,
        replace_line=replace_line,
        distance_marginalization=distance_marginalization,
    )

    assert (
        "frequency-domain-source-model="
        "bilby.gw.source.cbc_plus_sine_gaussians\n"
    ) in rendered
    assert (
        "conversion-function="
        "bilby.gw.conversion.convert_to_cbc_plus_sine_gaussian_parameters\n"
    ) in rendered
    assert (
        "generation-function="
        "bilby.gw.conversion.generate_all_cbc_plus_sine_gaussian_parameters\n"
    ) in rendered
    assert f"distance-marginalization={distance_marginalization}\n" in rendered
    if distance_marginalization:
        assert "distance-marginalization-lookup-table=None\n" in rendered


def test_sine_gaussian_distance_validation_rejects_enabled_marginalization():
    module = load_submission_sine_gaussian_utils_module()
    config = module.SineGaussianConfiguration(total_components=1, mode="coherent")

    with pytest.raises(
        ValueError,
        match="requires GravitationalWaveTransient",
    ):
        module.validate_sine_gaussian_distance_marginalization(
            "distance-marginalization=True\n",
            config,
        )


def test_submission_preflight_accepts_local_and_remote_inputs(tmp_path):
    module = load_submission_sine_gaussian_utils_module()
    frame = tmp_path / "frame_data.gwf"
    psd = tmp_path / "psd.dat"
    calibration = tmp_path / "calibration.txt"
    transfer_directory = tmp_path / "staged_data"
    for path in (frame, psd, calibration):
        path.write_text("data", encoding="utf-8")
    transfer_directory.mkdir()

    module.validate_submission_local_paths(
        "\n".join(
            [
                f"data-dict={{ H1:file://localhost{frame}, "
                "L1:osdf:///igwn/frame.gwf }}",
                f"psd-dict={{ H1:{psd} }}",
                f"spline-calibration-envelope-dict={{ H1:{calibration} }}",
                f"additional-transfer-paths=[{transfer_directory}]",
            ]
        ),
        base_directory=tmp_path,
    )


def test_submission_preflight_reports_every_missing_input(tmp_path):
    module = load_submission_sine_gaussian_utils_module()
    paths = {
        "data-dict": tmp_path / "frame.gwf",
        "psd-dict": tmp_path / "psd.dat",
        "spline-calibration-envelope-dict": tmp_path / "calibration.txt",
        "additional-transfer-paths": tmp_path / "staged_data",
    }
    ini_text = "\n".join(
        [
            f"data-dict={{ H1:{paths['data-dict']} }}",
            f"psd-dict={{ H1:{paths['psd-dict']} }}",
            "spline-calibration-envelope-dict="
            f"{{ H1:{paths['spline-calibration-envelope-dict']} }}",
            f"additional-transfer-paths=[{paths['additional-transfer-paths']}]",
        ]
    )

    with pytest.raises(FileNotFoundError) as exc:
        module.validate_submission_local_paths(
            ini_text,
            base_directory=tmp_path,
        )

    for setting, path in paths.items():
        assert f"{setting}: {path}" in str(exc.value)


def test_independently_localized_coherent_configuration_and_priors():
    module = load_submission_sine_gaussian_utils_module()

    configurations = module.resolve_sine_gaussian_configurations(
        num_sine_gaussians=1,
        range_mode=False,
        mode="coherent-independent",
        incoherent_detectors=None,
        incoherent_counts_spec=None,
        detectors=("H1", "L1"),
    )

    assert configurations == [
        module.SineGaussianConfiguration(
            total_components=1,
            mode="coherent-independent",
        )
    ]
    assert configurations[0].label_suffix == "_sg_coherent_independent_1"
    prior = module.build_sine_gaussian_prior_block(
        configurations[0],
        minimum_frequency=20.0,
        maximum_frequency=448.0,
    )
    assert "independent_sine_gaussian_ra = Uniform(" in prior
    assert "independent_sine_gaussian_dec = Cosine(" in prior
    assert "independent_sine_gaussian_psi = Uniform(" in prior
    assert "independent_sine_gaussian_0_hrss = LogUniform(" in prior


@pytest.mark.parametrize(
    ("mode", "detector_counts", "first", "second"),
    [
        ("coherent", (), "sine_gaussian_0_", "sine_gaussian_1_"),
        (
            "coherent-independent", (),
            "independent_sine_gaussian_0_", "independent_sine_gaussian_1_",
        ),
        (
            "incoherent", (("H1", 2),),
            "sine_gaussian_0_H1_", "sine_gaussian_1_H1_",
        ),
    ],
)
def test_uniform_hrss_priors_preserve_component_ordering(
    mode, detector_counts, first, second
):
    module = load_submission_sine_gaussian_utils_module()
    config = module.SineGaussianConfiguration(
        total_components=2, mode=mode, detector_counts=detector_counts
    )

    prior = module.build_sine_gaussian_prior_block(
        config, minimum_frequency=20, maximum_frequency=448, hrss_prior="uniform"
    )

    assert f"{first}hrss = Uniform(name='{first}hrss'," in prior
    assert (
        f"{second}hrss = bilby.gw.prior.ConditionalUpperBoundedUniform("
        f"name='{second}hrss', minimum=1e-24, maximum=1e-20, "
        f"upper_bound_name='{first}hrss')"
    ) in prior
    assert "LogUniform" not in prior


@pytest.mark.parametrize("mode", ["joint", "sg_phase"])
def test_coherent_sg_integration(mode):
    module = load_submission_sine_gaussian_utils_module()
    config = module.SineGaussianConfiguration(total_components=1, mode="coherent")
    ini = (
        "frequency-domain-source-model=lal_binary_black_hole\n"
        "conversion-function=None\ngeneration-function=None\n"
        "distance-marginalization=True\ndistance-marginalization-lookup-table=old.npz\n"
        "likelihood-type=bilby.gw.likelihood.GravitationalWaveTransient\n"
    )
    rendered = module.apply_sine_gaussian_waveform_settings(
        ini, config, replace_line=replace_line, sg_integration=mode, sg_order=12,
    )
    assert "distance-marginalization=False\n" in rendered
    assert "distance-marginalization-lookup-table=None\n" in rendered
    assert "likelihood-type=bilby.gw.likelihood.joint_cbc_sg.JointCBCSGTransient\n" in rendered
    assert "generation-function=bilby.gw.likelihood.joint_cbc_sg.generate_joint_parameters\n" in rendered
    assert module.parse_template_value(module._ini_setting(rendered, "extra-likelihood-kwargs")) == dict(
        sg_mode=mode, sg_order=12
    )
    with pytest.raises(ValueError):
        module.apply_sine_gaussian_waveform_settings(
            ini, config, replace_line=replace_line, sg_integration=mode, distance_marginalization=True,
        )
