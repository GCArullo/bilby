import importlib.util
import ast
import sys
from pathlib import Path

import numpy as np
import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = (
    REPO_ROOT
    / "examples"
    / "gw_examples"
    / "data_examples"
    / "Cluster_runs_and_utils"
    / "submit_runs_injection.py"
)


def load_submit_runs_injection_module():
    script_dir = SCRIPT_PATH.parent
    sys.path.insert(0, str(script_dir))
    try:
        spec = importlib.util.spec_from_file_location(
            "submit_runs_injection_test_module",
            SCRIPT_PATH,
        )
        module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        module.resolve_container_image = (
            lambda use_container, **kwargs: "/tmp/test-container.sif" if use_container else None
        )
        return module
    finally:
        sys.modules.pop("submit_runs_injection_test_module", None)
        sys.path.pop(0)


def stub_injection_staging(monkeypatch, module, tmp_path):
    monkeypatch.setattr(
        module, "resolve_posterior_path", lambda args: tmp_path / "posterior.h5"
    )

    def stage_bundle(base_dir, args, template_settings, posterior_path, config):
        detectors = template_settings["detectors"]
        stage_dir = base_dir / "staged"
        return dict(
            staged_label_prefix="test_injection",
            stage_dir=stage_dir,
            metadata_path=stage_dir / "metadata.json",
            data_paths={
                detector: str(stage_dir / f"{detector}.hdf5") for detector in detectors
            },
            psd_paths={
                detector: str(stage_dir / f"{detector}_psd.dat")
                for detector in detectors
            },
            likelihood_nu=8.0,
            detector_dependent_nu=False,
            injection_parameters={},
        )

    monkeypatch.setattr(module, "stage_injection_bundle", stage_bundle)


def test_num_frequency_bands_defaults_to_one():
    module = load_submit_runs_injection_module()
    parser = module.build_parser()

    args = parser.parse_args([])

    assert args.injection_noise == "student"
    assert args.num_frequency_bands is None
    assert args.noise_generation_seed is None
    assert args.maxmcmc is None
    assert args.require_epnfs is False
    assert module.hypothesis_list(args) == ["gaussian"]


def test_accounting_user_defaults_to_home_basename(monkeypatch):
    monkeypatch.setenv("HOME", "/home/name.surname")

    module = load_submit_runs_injection_module()
    parser = module.build_parser()
    args = parser.parse_args([])

    assert module.DEFAULT_ACCOUNTING_USER == "name.surname"
    assert args.accounting_user == "name.surname"


def test_submit_runs_preflights_local_inputs(monkeypatch, tmp_path):
    module = load_submit_runs_injection_module()
    ini_dir = tmp_path / "ini_files"
    ini_dir.mkdir()
    ini_path = ini_dir / "run.ini"
    ini_path.write_text(
        f"additional-transfer-paths=[{tmp_path / 'missing_staged_data'}]\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(module.shutil, "which", lambda executable: executable)
    monkeypatch.setattr(
        module.subprocess,
        "run",
        lambda *args, **kwargs: pytest.fail("bilby_pipe should not be called"),
    )

    with pytest.raises(FileNotFoundError, match="missing_staged_data"):
        module.submit_runs([ini_path], "bilby_pipe")


@pytest.mark.parametrize("distance_marginalization", [False, True])
def test_injection_duration_is_available_and_rendered_into_ini(tmp_path, distance_marginalization):
    module = load_submit_runs_injection_module()
    parser = module.build_parser()

    args = parser.parse_args(["--injection-duration", "12.5"])
    args.distance_marginalization = distance_marginalization
    args.accounting_user = "acct"
    args.require_epnfs = False
    args.test_injection = False
    args.nlive = 10
    args.naccept = 3
    args.frequency_domain_injection = False

    ini_template = "\n".join(
        [
            "accounting-user=old",
            "queue=None",
            "create-summary=False",
            "environment-variables={}",
            "summarypages-arguments=None",
            "duration=8.0",
            "data-dict=None",
            "data-format=gwf",
            "calibration-model=CubicSpline",
            "calibration-correction-type=data",
            "spline-calibration-envelope-dict={H1: old.dat}",
            "channel-dict=None",
            "psd-dict=None",
            "additional-transfer-paths=None",
            "sampler-kwargs={'nlive': 1}",
            "likelihood-type=old",
            "distance-marginalization=False",
            "distance-marginalization-lookup-table=old.npz",
            "extra-likelihood-kwargs=old",
            "",
        ]
    )
    template_settings = dict(
        detectors=("H1",),
        duration=args.injection_duration,
        minimum_frequency={"H1": 20.0, "waveform": 10.0},
        maximum_frequency=448.0,
        reference_frequency=10.0,
        waveform_approximant="NRSur7dq4",
        sampler_kwargs={"nlive": 1},
    )

    rendered = module.render_ini(
        ini_template,
        args=args,
        template_settings=template_settings,
        num_frequency_bands=1,
        detector_dependent_nu=False,
        likelihood_nu=None,
        label="label",
        outdir=tmp_path / "out",
        webdir=tmp_path / "web",
        prior_path=tmp_path / "prior.prior",
        data_paths={"H1": str(tmp_path / "H1.hdf5")},
        psd_paths={"H1": str(tmp_path / "H1_psd.dat")},
        stage_dir=tmp_path / "staged_data",
        hypothesis="gaussian",
        sine_gaussian_config=type(
            "Config",
            (),
            dict(enabled=False, total_components=0),
        )(),
    )

    assert args.injection_duration == 12.5
    assert f"distance-marginalization={distance_marginalization}\n" in rendered
    assert "duration=12.5\n" in rendered


def test_injected_sine_gaussian_validation_rejects_out_of_bounds_component():
    module = load_submit_runs_injection_module()

    with pytest.raises(ValueError, match="outside prior bounds"):
        module.validate_injected_sine_gaussian_component(
            dict(
                hrss=1e-22,
                Q=8.0,
                frequency=500.0,
                time_offset=0.0,
                phase_offset=0.0,
            ),
            frequency_minimum=20.0,
            frequency_maximum=448.0,
        )


def test_student_likelihood_runs_student_only_by_default():
    module = load_submit_runs_injection_module()
    parser = module.build_parser()

    args = parser.parse_args(["--likelihood", "student"])

    assert args.num_frequency_bands is None
    assert module.hypothesis_list(args) == ["student", "gaussian"]


def test_student_likelihood_can_disable_default_gaussian():
    module = load_submit_runs_injection_module()
    parser = module.build_parser()

    args = parser.parse_args(["--likelihood", "student", "--no-add-gaussian"])

    assert module.hypothesis_list(args) == ["student"]


def test_gaussian_likelihood_rejects_explicit_num_frequency_bands():
    module = load_submit_runs_injection_module()
    parser = module.build_parser()

    args = parser.parse_args(["--likelihood", "gaussian", "--num-frequency-bands", "2"])

    with pytest.raises(
        ValueError,
        match="--likelihood gaussian cannot be combined with --num-frequency-bands",
    ):
        module.hypothesis_list(args)


def test_add_gaussian_requires_student_likelihood():
    module = load_submit_runs_injection_module()
    parser = module.build_parser()

    args = parser.parse_args(["--add-gaussian"])

    with pytest.raises(
        ValueError,
        match="--add-gaussian requires --likelihood student",
    ):
        module.hypothesis_list(args)


def test_student_likelihood_keeps_gaussian_companion_for_multiple_frequency_bands():
    module = load_submit_runs_injection_module()
    parser = module.build_parser()

    args = parser.parse_args(["--likelihood", "student", "--num-frequency-bands", "4"])

    assert module.hypothesis_list(args) == ["student", "gaussian"]


def test_main_allows_gaussian_default_band_count_with_dry_run(monkeypatch, tmp_path):
    module = load_submit_runs_injection_module()
    base_dir = tmp_path / "runs"
    stub_injection_staging(monkeypatch, module, tmp_path)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(SCRIPT_PATH),
            "--likelihood",
            "gaussian",
            "--num-sine-gaussians",
            "1",
            "--sine-gaussian-mode",
            "coherent",
            "--dry-run",
            "--base-dir",
            str(base_dir),
        ],
    )

    assert module.main() == 0
    ini_paths = list(base_dir.rglob("*.ini"))
    assert ini_paths
    assert list(base_dir.rglob("*.prior"))

    gaussian_ini = ini_paths[0].read_text(encoding="utf-8")
    assert "calibration-model=None" in gaussian_ini
    assert "calibration-correction-type=None" in gaussian_ini
    assert "spline-calibration-envelope-dict=None" in gaussian_ini
    assert (
        "frequency-domain-source-model="
        "bilby.gw.source.cbc_plus_sine_gaussians\n"
    ) in gaussian_ini
    assert "distance-marginalization=False\n" in gaussian_ini
    assert (
        "generation-function="
        "bilby.gw.conversion.generate_all_cbc_plus_sine_gaussian_parameters\n"
    ) in gaussian_ini
    assert "queue=None\n" in gaussian_ini
    assert "transfer-files=True\n" in gaussian_ini
    assert "osg=True\n" in gaussian_ini
    assert "desired-sites=None\n" in gaussian_ini

    ini_settings = dict(
        line.split("=", maxsplit=1)
        for line in gaussian_ini.splitlines()
        if "=" in line
    )
    environment_variables = ast.literal_eval(
        ini_settings["environment-variables"]
    )
    assert "LAL_DATA_PATH" not in environment_variables
    assert Path(ini_settings["webdir"]) == Path(ini_settings["outdir"]) / "web"


@pytest.mark.parametrize("sample", [None, "acceptance-walk", "act-walk", "rwalk", "unif"])
def test_render_ini_writes_sampler_controls(tmp_path, sample):
    module = load_submit_runs_injection_module()
    parser = module.build_parser()

    args = parser.parse_args(["--maxmcmc", "10000"])
    args.accounting_user = "acct"
    args.require_epnfs = False
    args.test_injection = False
    args.nlive = 10
    args.naccept = 3
    args.frequency_domain_injection = False

    ini_template = "\n".join(
        [
            "accounting-user=old",
            "queue=None",
            "create-summary=False",
            "environment-variables={}",
            "summarypages-arguments=None",
            "calibration-prior-boundary=reflective",
            "data-dict=None",
            "data-format=gwf",
            "calibration-model=CubicSpline",
            "calibration-correction-type=data",
            "spline-calibration-envelope-dict={H1: old.dat}",
            "channel-dict=None",
            "psd-dict=None",
            "additional-transfer-paths=None",
            "sampler-kwargs={'nlive': 1, 'maxmcmc': 5000}",
            "likelihood-type=old",
            "extra-likelihood-kwargs=old",
            "",
        ]
    )
    template_settings = dict(
        detectors=("H1",),
        minimum_frequency={"H1": 20.0, "waveform": 10.0},
        maximum_frequency=448.0,
        reference_frequency=10.0,
        waveform_approximant="NRSur7dq4",
        sampler_kwargs={"nlive": 1, "maxmcmc": 5000},
    )

    if sample is not None:
        template_settings["sampler_kwargs"]["sample"] = sample

    rendered = module.render_ini(
        ini_template,
        args=args,
        template_settings=template_settings,
        num_frequency_bands=1,
        detector_dependent_nu=False,
        likelihood_nu=None,
        label="label",
        outdir=tmp_path / "out",
        webdir=tmp_path / "web",
        prior_path=tmp_path / "prior.prior",
        data_paths={"H1": str(tmp_path / "H1.hdf5")},
        psd_paths={"H1": str(tmp_path / "H1_psd.dat")},
        stage_dir=tmp_path / "staged_data",
        hypothesis="gaussian",
        sine_gaussian_config=type(
            "Config",
            (),
            dict(enabled=False, total_components=0),
        )(),
    )

    sampler_line = next(
        line for line in rendered.splitlines()
        if line.startswith("sampler-kwargs=")
    )
    sampler_kwargs = ast.literal_eval(sampler_line.split("=", 1)[1])
    assert sampler_kwargs["maxmcmc"] == 10000
    boundary = "reflective" if sample == "unif" else "None"
    assert f"calibration-prior-boundary={boundary}\n" in rendered


def test_main_creates_summarypages_without_recalib_parameters_by_default(
    monkeypatch, tmp_path
):
    module = load_submit_runs_injection_module()
    base_dir = tmp_path / "runs"
    stub_injection_staging(monkeypatch, module, tmp_path)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(SCRIPT_PATH),
            "--likelihood",
            "gaussian",
            "--dry-run",
            "--base-dir",
            str(base_dir),
            "--injection-noise",
            "gaussian",
        ],
    )

    assert module.main() == 0

    gaussian_ini = next(base_dir.rglob("*.ini")).read_text(encoding="utf-8")
    summary_line = next(
        line for line in gaussian_ini.splitlines()
        if line.startswith("summarypages-arguments=")
    )
    summary_arguments = ast.literal_eval(summary_line.split("=", 1)[1])
    assert "create-summary=True\n" in gaussian_ini
    assert summary_arguments["ignore_parameters"] == ["recalib*"]
    assert summary_arguments["disable_interactive"] is True
    assert "calibration" not in summary_arguments
    assert set(summary_arguments["psd"]) == {"H1", "L1"}


def test_stage_injection_bundle_writes_psd_on_staged_frequency_grid(
    monkeypatch, tmp_path
):
    module = load_submit_runs_injection_module()
    args = type(
        "Args",
        (),
        dict(
            label_prefix="label",
            injection_noise="gaussian",
            likelihood="gaussian",
            num_frequency_bands=1,
            detector_dependent_nu=False,
            nu_injection="2.1",
            noise_generation_seed=98765,
            frequency_domain_injection=True,
        ),
    )()
    template_settings = dict(
        detectors=("H1",),
        duration=12.0,
        trigger_time=100.0,
        post_trigger_duration=2.0,
        sampling_frequency=4.0,
        sampling_seed=123,
        minimum_frequency={"H1": 0.0, "waveform": 0.0},
        maximum_frequency=2.0,
        reference_frequency=1.0,
        waveform_approximant="NRSur7dq4",
    )
    sine_gaussian_config = type(
        "Config",
        (),
        dict(
            enabled=False,
            mode="none",
            total_components=0,
            detector_counts=(),
            label_suffix="",
        ),
    )()
    staged_frequencies = np.array([0.0, 0.5, 1.0, 1.5, 2.0])
    staged_psd = np.array([10.0, 11.0, 12.0, 13.0, 14.0])

    class FakeInterferometer:
        name = "H1"
        frequency_array = staged_frequencies
        power_spectral_density_array = staged_psd
        frequency_domain_strain = np.zeros_like(staged_frequencies, dtype=complex)
        start_time = 90.0
        duration = 12.0
        sampling_frequency = 4.0

    class FakeInterferometers(list):
        def inject_signal(self, parameters, waveform_generator):
            self.injected_parameters = parameters
            self.waveform_generator = waveform_generator

    seed_calls = []
    monkeypatch.setattr(module.bilby.core.utils.random, "seed", seed_calls.append)
    monkeypatch.setattr(
        module,
        "load_maximum_likelihood_injection",
        lambda posterior_path: ({"mass_1": 30.0}, 1.0, 0),
    )
    monkeypatch.setattr(
        module,
        "load_psds",
        lambda posterior_path, detectors: {
            "H1": (np.array([0.0, 1.0, 2.0]), np.array([1.0, 2.0, 3.0]))
        },
    )
    monkeypatch.setattr(
        module,
        "build_interferometers",
        lambda *args, **kwargs: FakeInterferometers([FakeInterferometer()]),
    )
    monkeypatch.setattr(
        module,
        "build_waveform_generator",
        lambda *args, **kwargs: object(),
    )
    monkeypatch.setattr(
        module,
        "load_test_injection_chirp_mass_bounds",
        lambda posterior_path: (1.0, 2.0),
    )

    bundle = module.stage_injection_bundle(
        tmp_path,
        args,
        template_settings,
        tmp_path / "posterior.h5",
        sine_gaussian_config,
    )

    psd = np.loadtxt(bundle["psd_paths"]["H1"])
    assert seed_calls == [98765]
    np.testing.assert_array_equal(psd[:, 0], staged_frequencies)
    np.testing.assert_array_equal(psd[:, 1], staged_psd)


def test_main_student_multi_band_writes_single_gaussian_companion(
    monkeypatch, tmp_path
):
    module = load_submit_runs_injection_module()
    base_dir = tmp_path / "runs"
    stub_injection_staging(monkeypatch, module, tmp_path)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(SCRIPT_PATH),
            "--likelihood",
            "student",
            "--num-frequency-bands",
            "4",
            "--dry-run",
            "--base-dir",
            str(base_dir),
            "--injection-noise",
            "gaussian",
        ],
    )

    assert module.main() == 0

    gaussian_ini_paths = sorted(base_dir.rglob("*_gaussian.ini"))
    student_ini_paths = sorted(base_dir.rglob("*_student.ini"))

    assert len(gaussian_ini_paths) == 1
    assert len(student_ini_paths) == 1

    gaussian_ini = gaussian_ini_paths[0].read_text(encoding="utf-8")
    student_ini = student_ini_paths[0].read_text(encoding="utf-8")
    assert "__NUM_FREQUENCY_BANDS__" not in gaussian_ini
    assert "num-frequency-bands=4" not in gaussian_ini
    assert "'num_frequency_bands': 4" not in gaussian_ini
    for ini_text in (gaussian_ini, student_ini):
        assert "calibration-model=None" in ini_text
        assert "calibration-correction-type=None" in ini_text
        assert "spline-calibration-envelope-dict=None" in ini_text


def test_main_submits_by_default(monkeypatch, tmp_path):
    module = load_submit_runs_injection_module()
    ini_path = tmp_path / "ini_files" / "run.ini"
    submitted = {}

    def fake_prepare_runs(args):
        assert args.dry_run is False
        return [ini_path]

    def fake_submit_runs(ini_paths, executable):
        submitted["ini_paths"] = ini_paths
        submitted["executable"] = executable

    monkeypatch.setattr(module, "prepare_runs", fake_prepare_runs)
    monkeypatch.setattr(module, "submit_runs", fake_submit_runs)
    monkeypatch.setattr(sys, "argv", [str(SCRIPT_PATH)])

    assert module.main() == 0
    assert submitted == {
        "ini_paths": [ini_path],
        "executable": "bilby_pipe",
    }


def test_main_dry_run_skips_submit(monkeypatch, tmp_path):
    module = load_submit_runs_injection_module()
    ini_path = tmp_path / "ini_files" / "run.ini"
    submitted = {}

    def fake_prepare_runs(args):
        assert args.dry_run is True
        return [ini_path]

    def fake_submit_runs(ini_paths, executable):
        submitted["ini_paths"] = ini_paths
        submitted["executable"] = executable

    monkeypatch.setattr(module, "prepare_runs", fake_prepare_runs)
    monkeypatch.setattr(module, "submit_runs", fake_submit_runs)
    monkeypatch.setattr(sys, "argv", [str(SCRIPT_PATH), "--dry-run"])

    assert module.main() == 0
    assert submitted == {}


def test_direct_epsilon_recovery_keeps_cbc_injection(monkeypatch, tmp_path):
    module = load_submit_runs_injection_module()
    stub_injection_staging(monkeypatch, module, tmp_path)
    for high in ("0.5", "2"):
        monkeypatch.setattr(sys, "argv", [
            str(SCRIPT_PATH), "--likelihood", "gaussian", "--num-sine-gaussians", "1",
            "--sg-integration", "epsilon", "--sg-bounds", "0.001", high,
            "--injection-noise", "zero-gaussian", "--dry-run", "--base-dir", str(tmp_path),
        ])
        assert module.main() == 0
    priors = list((tmp_path / "Priors").glob("*.prior"))
    assert len(priors) == 2
    for prior in priors:
        text = prior.read_text()
        assert "sg_epsilon = LogUniform" in text and "sine_gaussian_0_hrss" not in text
        ini = (tmp_path / "ini_files" / (prior.stem + ".ini")).read_text()
        assert "calibration-model=CubicSpline" in ini
        assert "'sg_mode': 'epsilon'" in ini


def test_intrinsic_sg_recovery(monkeypatch, tmp_path):
    module = load_submit_runs_injection_module()
    stub_injection_staging(monkeypatch, module, tmp_path)
    monkeypatch.setattr(sys, "argv", [
        str(SCRIPT_PATH), "--likelihood", "gaussian", "--num-sine-gaussians", "3",
        "--sg-integration", "intrinsic", "--sg-prior", "LogUniform", "--sg-bounds", "0.1", "1000",
        "--sg-marginalize", "all", "--sg-points", "131072",
        "--condor-job-priority", "0",
        "--injection-noise", "zero-gaussian", "--dry-run", "--base-dir", str(tmp_path),
    ])
    assert module.main() == 0
    prior, = (tmp_path / "Priors").glob("*intrinsic*.prior")
    text = prior.read_text()
    assert "_hrss" not in text and "sg_epsilon =" not in text
    assert "sine_gaussian_0_intrinsic_epsilon = LogUniform" in text
    assert "upper_bound_name='sine_gaussian_1_intrinsic_epsilon'" in text
    ini = (tmp_path / "ini_files" / (prior.stem + ".ini")).read_text()
    assert "'sg_mode': 'intrinsic'" in ini and "generate_joint_parameters" in ini
    assert "condor-job-priority=0" in ini.splitlines()
    assert "'sg_marginalize': 'all'" in ini and "'sg_points': 131072" in ini
    assert "_all_n131072_" in prior.stem


@pytest.mark.parametrize("mode,field", [("intrinsic", "intrinsic_epsilon"), ("intrinsic_mass_scaled", "mass_scaled_epsilon")])
def test_intrinsic_amplitude_priors(monkeypatch, tmp_path, mode, field):
    module = load_submit_runs_injection_module()
    stub_injection_staging(monkeypatch, module, tmp_path)
    common = [
        str(SCRIPT_PATH), "--likelihood", "gaussian", "--num-sine-gaussians", "2",
        "--sg-integration", mode, "--sg-marginalize", "all",
        "--injection-noise", "zero-gaussian", "--dry-run", "--base-dir", str(tmp_path),
    ]
    for options in (["--sg-bounds", "0", "10"], ["--sg-prior", "Quadratures", "--sg-sigma", "2"]):
        monkeypatch.setattr(sys, "argv", common + options)
        assert module.main() == 0
    uniform, = (tmp_path / "Priors").glob("*_Uniform_*.prior")
    quadratures, = (tmp_path / "Priors").glob("*_Quadratures_sigma2p0_*.prior")
    for prior in (uniform, quadratures):
        ini = (tmp_path / "ini_files" / (prior.stem + ".ini")).read_text()
        assert "condor-job-priority=100" in ini.splitlines()
    assert uniform.read_text().count(f"_{field} = Uniform(") == 2
    assert quadratures.read_text().count(f"_{field} = bilby.gw.prior.Quadratures(") == 2
    assert quadratures.read_text().count("sigma=2.0)") == 2
