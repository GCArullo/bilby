import importlib.util
import ast
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = (
    REPO_ROOT
    / "examples"
    / "gw_examples"
    / "data_examples"
    / "Cluster_runs_and_utils"
    / "submit_runs_real_data.py"
)


def load_submit_runs_real_data_module():
    script_dir = SCRIPT_PATH.parent
    sys.path.insert(0, str(script_dir))
    try:
        spec = importlib.util.spec_from_file_location(
            "submit_runs_real_data_test_module",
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
        sys.modules.pop("submit_runs_real_data_test_module", None)
        sys.path.pop(0)


def test_num_frequency_bands_defaults_to_one():
    module = load_submit_runs_real_data_module()
    parser = module.build_argument_parser(SCRIPT_PATH.parent)

    args = parser.parse_args([])

    assert args.num_frequency_bands is None
    assert args.maxmcmc is None
    assert args.require_epnfs is False
    assert args.sine_gaussian_hrss_prior == "loguniform"
    assert module.hypothesis_list(args) == ["gaussian"]


@pytest.mark.parametrize('eccentric', [False, True])
@pytest.mark.parametrize('sg_count', [0, 1])
def test_dali_run_configuration(monkeypatch, tmp_path, eccentric, sg_count):
    module = load_submit_runs_real_data_module()
    approximant = 'TEOBResumS_Dali' + ('_Ecc' if eccentric else '')
    monkeypatch.setattr(sys, 'argv', [
        str(SCRIPT_PATH), '--event', 'GW231123', '--likelihood', 'gaussian',
        '--waveform-approximant', approximant, '--num-sine-gaussians', str(sg_count),
        '--dry-run', '--ini-dir', str(tmp_path / 'ini'),
        '--prior-dir', str(tmp_path / 'prior'), '--home-dir', str(tmp_path),
    ])
    assert module.main() == 0
    ini_path, = (tmp_path / 'ini').glob('*.ini')
    prior_path, = (tmp_path / 'prior').glob('*.prior')
    ini, prior = ini_path.read_text(), prior_path.read_text()
    assert 'waveform-generator=bilby.gw.waveform_generator.WaveformGenerator' in ini
    source = 'cbc_plus_sine_gaussians' if sg_count else 'teobresums_dali_binary_black_hole'
    assert f'frequency-domain-source-model=bilby.gw.source.{source}' in ini
    assert ('eccentricity = Uniform' in prior) == eccentric
    assert ('true_anomaly = Uniform' in prior) == eccentric
    assert ('sine_gaussian_0_hrss' in prior) == bool(sg_count)


def test_uniform_hrss_dry_run_keeps_cbc_and_uses_separate_output(monkeypatch, tmp_path):
    module = load_submit_runs_real_data_module()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(SCRIPT_PATH), "--event", "GW231123", "--likelihood", "gaussian",
            "--num-sine-gaussians", "2", "--sine-gaussian-mode", "coherent",
            "--sine-gaussian-hrss-prior", "uniform", "--dry-run",
            "--ini-dir", str(tmp_path / "ini"),
            "--prior-dir", str(tmp_path / "prior"),
            "--home-dir", str(tmp_path),
        ],
    )

    assert module.main() == 0
    ini_path, = (tmp_path / "ini").glob("*.ini")
    prior_path, = (tmp_path / "prior").glob("*.prior")
    ini = ini_path.read_text()
    prior = prior_path.read_text()
    assert "_sg_coherent_2_hrss_uniform" in ini_path.name
    assert "_sg_coherent_2_hrss_uniform" in prior_path.name
    assert "bilby.gw.source.cbc_plus_sine_gaussians" in ini
    assert "chirp_mass" in prior
    assert "sine_gaussian_0_hrss = Uniform(" in prior
    assert "sine_gaussian_1_hrss = bilby.gw.prior.ConditionalUpperBoundedUniform(" in prior
    from bilby.gw.prior import BBHPriorDict

    priors = BBHPriorDict(filename=str(prior_path))
    samples = priors.sample_subset(
        keys=["sine_gaussian_0_hrss", "sine_gaussian_1_hrss"], size=100
    )
    assert all(
        samples["sine_gaussian_1_hrss"] <= samples["sine_gaussian_0_hrss"]
    )


@pytest.mark.parametrize("mode", ["coherent", "coherent-independent", "incoherent"])
def test_sg_only_configs_keep_extrinsic_but_not_cbc_priors(monkeypatch, tmp_path, mode):
    module = load_submit_runs_real_data_module()
    argv = [
        str(SCRIPT_PATH), "--event", "GW231123", "--likelihood", "gaussian",
        "--sg-only", "--num-sine-gaussians", "2", "--sine-gaussian-mode", mode,
        "--dry-run", "--ini-dir", str(tmp_path / "ini"),
        "--prior-dir", str(tmp_path / "prior"), "--home-dir", str(tmp_path),
    ]
    if mode == "incoherent":
        argv.extend(["--incoherent-sg-counts", "H1=1", "L1=1"])
    monkeypatch.setattr(sys, "argv", argv)
    assert module.main() == 0
    ini_path, = (tmp_path / "ini").glob("*.ini")
    prior_path, = (tmp_path / "prior").glob("*.prior")
    ini = ini_path.read_text()
    prior = prior_path.read_text()
    assert "_sg_only_" in ini_path.name
    assert "bilby.gw.source.sine_gaussians" in ini
    assert "bilby.core.prior.ConditionalPriorDict" in ini
    assert "time-reference=L1" in ini
    assert "calibration-model=CubicSpline" in ini
    assert "identity_map_generation" in ini
    assert "chirp_mass" not in prior
    assert "luminosity_distance" not in prior
    assert "independent_sine_gaussian" not in prior
    assert "psi = Uniform" in prior
    assert "dec = Cosine" in prior
    assert "ConditionalUpperBoundedLogUniform" in prior or mode == "incoherent"
    assert "minimum=-0.15, maximum=0.15" in prior


def test_accounting_user_defaults_to_home_basename(monkeypatch):
    monkeypatch.setenv("HOME", "/home/name.surname")

    module = load_submit_runs_real_data_module()
    parser = module.build_argument_parser(SCRIPT_PATH.parent)
    args = parser.parse_args([])

    assert module.DEFAULT_ACCOUNTING_USER == "name.surname"
    assert args.accounting_user == "name.surname"


def test_default_output_bases_are_under_public_event_directory(tmp_path):
    module = load_submit_runs_real_data_module()

    outdir_base, webdir_base = module.default_output_bases(
        tmp_path,
        "GW231123/t_Student/Runs",
    )

    event_dir = tmp_path / "public_html" / "GW231123" / "t_Student"
    assert Path(outdir_base) == event_dir / "Runs"
    assert Path(webdir_base) == event_dir / "Runs"
    assert Path(webdir_base) / "run-name" / "web" == (
        Path(outdir_base) / "run-name" / "web"
    )


def test_submit_run_preflights_local_inputs(monkeypatch, tmp_path):
    module = load_submit_runs_real_data_module()
    ini_path = tmp_path / "run.ini"
    ini_path.write_text(
        f"psd-dict={{ H1:{tmp_path / 'missing_psd.dat'} }}\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        module.subprocess,
        "run",
        lambda *args, **kwargs: pytest.fail("bilby_pipe should not be called"),
    )

    with pytest.raises(FileNotFoundError, match="missing_psd.dat"):
        module.submit_run(ini_path, submit_directory=tmp_path)


def test_student_likelihood_runs_student_and_gaussian_by_default():
    module = load_submit_runs_real_data_module()
    parser = module.build_argument_parser(SCRIPT_PATH.parent)

    args = parser.parse_args(["--likelihood", "student"])

    assert args.num_frequency_bands is None
    assert module.hypothesis_list(args) == ["student", "gaussian"]


def test_student_likelihood_can_disable_default_gaussian():
    module = load_submit_runs_real_data_module()
    parser = module.build_argument_parser(SCRIPT_PATH.parent)

    args = parser.parse_args(["--likelihood", "student", "--no-add-gaussian"])

    assert module.hypothesis_list(args) == ["student"]


def test_gaussian_likelihood_rejects_explicit_num_frequency_bands():
    module = load_submit_runs_real_data_module()
    parser = module.build_argument_parser(SCRIPT_PATH.parent)

    args = parser.parse_args(["--likelihood", "gaussian", "--num-frequency-bands", "2"])

    with pytest.raises(
        ValueError,
        match="--likelihood gaussian cannot be combined with --num-frequency-bands",
    ):
        module.hypothesis_list(args)


def test_add_gaussian_requires_student_likelihood():
    module = load_submit_runs_real_data_module()
    parser = module.build_argument_parser(SCRIPT_PATH.parent)

    args = parser.parse_args(["--add-gaussian"])

    with pytest.raises(
        ValueError,
        match="--add-gaussian requires --likelihood student",
    ):
        module.hypothesis_list(args)


def test_student_likelihood_keeps_gaussian_companion_for_multiple_frequency_bands():
    module = load_submit_runs_real_data_module()
    parser = module.build_argument_parser(SCRIPT_PATH.parent)

    args = parser.parse_args(["--likelihood", "student", "--num-frequency-bands", "4"])

    assert module.hypothesis_list(args) == ["student", "gaussian"]


@pytest.mark.parametrize("distance_marginalization", [False, True])
def test_main_allows_gaussian_default_band_count_with_dry_run(
    monkeypatch, tmp_path, distance_marginalization
):
    monkeypatch.delenv("LAL_DATA_PATH", raising=False)
    module = load_submit_runs_real_data_module()
    ini_dir = tmp_path / "ini"
    prior_dir = tmp_path / "prior"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(SCRIPT_PATH),
            "--event",
            "GW231123",
            "--likelihood",
            "gaussian",
            "--num-sine-gaussians",
            "1",
            "--sine-gaussian-mode",
            "coherent",
            "--outdir-label",
            "long_label_" * 8,
            "--dry-run",
            "--ini-dir",
            str(ini_dir),
            "--prior-dir",
            str(prior_dir),
            "--home-dir",
            str(tmp_path),
        ] + (["--distance-marginalization"] if distance_marginalization else []),
    )

    assert module.main() == 0
    ini_paths = list(ini_dir.glob("*.ini"))
    assert ini_paths
    assert list(prior_dir.glob("*.prior"))

    ini_text = ini_paths[0].read_text(encoding="utf-8")
    assert (
        "frequency-domain-source-model="
        "bilby.gw.source.cbc_plus_sine_gaussians\n"
    ) in ini_text
    assert f"distance-marginalization={distance_marginalization}\n" in ini_text
    if distance_marginalization:
        assert "_distmarg" in ini_paths[0].name
        assert "distance-marginalization-lookup-table=None\n" in ini_text
    assert (
        "generation-function="
        "bilby.gw.conversion.generate_all_cbc_plus_sine_gaussian_parameters\n"
    ) in ini_text
    assert "queue=None\n" in ini_text
    assert "transfer-files=True\n" in ini_text
    assert "osg=True\n" in ini_text
    assert "desired-sites=None\n" in ini_text

    ini_settings = dict(
        line.split("=", maxsplit=1) for line in ini_text.splitlines() if "=" in line
    )
    environment_variables = ast.literal_eval(
        ini_settings["environment-variables"]
    )
    assert "LAL_DATA_PATH" not in environment_variables
    outdir = Path(ini_settings["outdir"])
    assert outdir.parent == (
        tmp_path / "public_html" / "GW231123" / "t_Student" / "Runs"
    )
    assert Path(ini_settings["webdir"]) == outdir / "web"
    assert len(outdir.name) > 48
    assert "calculate_multipole_snr" not in ast.literal_eval(
        ini_settings["summarypages-arguments"]
    )
    assert len(ast.literal_eval(ini_settings["summarypages-arguments"])["labels"][0]) <= 48


@pytest.mark.parametrize(
    ("event", "extra_args", "waveform_generator", "source_model"),
    [
        (
            "GW231123",
            ["--waveform-approximant", "SEOBNRv5PHM"],
            "bilby.gw.waveform_generator.GWSignalWaveformGenerator",
            "bilby.gw.source.lal_binary_black_hole",
        ),
        (
            "GW231123",
            [
                "--waveform-approximant",
                "SEOBNRv5PHM",
                "--num-sine-gaussians",
                "1",
                "--sine-gaussian-mode",
                "coherent",
            ],
            "bilby.gw.waveform_generator.WaveformGenerator",
            "bilby.gw.source.cbc_plus_sine_gaussians",
        ),
        (
            "GW230814",
            [],
            "bilby.gw.waveform_generator.WaveformGenerator",
            "bilby_tgr.pseob.source.gwsignal_binary_black_hole",
        ),
    ],
)
def test_main_selects_direct_generator_only_for_standard_seob(
    monkeypatch,
    tmp_path,
    event,
    extra_args,
    waveform_generator,
    source_model,
):
    module = load_submit_runs_real_data_module()
    ini_dir = tmp_path / "ini"
    prior_dir = tmp_path / "prior"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(SCRIPT_PATH),
            "--event",
            event,
            "--likelihood",
            "gaussian",
            "--no-container",
            "--dry-run",
            "--ini-dir",
            str(ini_dir),
            "--prior-dir",
            str(prior_dir),
            "--home-dir",
            str(tmp_path),
            *extra_args,
        ],
    )

    assert module.main() == 0
    ini_text = next(ini_dir.glob("*.ini")).read_text(encoding="utf-8")
    assert f"waveform-generator={waveform_generator}\n" in ini_text
    assert f"frequency-domain-source-model={source_model}\n" in ini_text
    if "SEOBNRv5PHM" in extra_args:
        summary_line = next(
            line for line in ini_text.splitlines()
            if line.startswith("summarypages-arguments=")
        )
        assert "NRSur_fits" not in ast.literal_eval(summary_line.split("=", 1)[1])
    environment_line = next(
        line for line in ini_text.splitlines()
        if line.startswith("environment-variables=")
    )
    environment_variables = ast.literal_eval(environment_line.split("=", 1)[1])
    assert environment_variables["LAL_DATA_PATH"] == "/scratch/lalsimulation"


def test_render_ini_writes_maxmcmc_override():
    module = load_submit_runs_real_data_module()
    ini_template = "\n".join(
        [
            "accounting-user=old",
            "queue=None",
            "create-summary=False",
            "environment-variables={}",
            "summarypages-arguments=None",
            "sampler-kwargs={'nlive': 2000, 'maxmcmc': 5000}",
            "likelihood-type=old",
            "extra-likelihood-kwargs=old",
            "waveform-approximant=old",
            "minimum-frequency=20",
            "",
        ]
    )
    template_settings = dict(
        minimum_frequency={"H1": 20.0, "waveform": 10.0},
        maximum_frequency=448.0,
        reference_frequency=10.0,
        waveform_approximant="NRSur7dq4",
        spline_calibration_envelope_dict=None,
        psd_dict=None,
        sampler_kwargs={"nlive": 2000, "maxmcmc": 5000},
    )

    rendered = module.render_ini(
        ini_template,
        hypothesis="gaussian",
        label="label",
        outdir="out",
        webdir="web",
        prior_file=Path("prior.prior"),
        band_count=1,
        detector_dependent_nu=False,
        working_directory=Path("working"),
        accounting_user="acct",
        container_image=None,
        require_epnfs=False,
        maxmcmc=10000,
        template_settings=template_settings,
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


def test_render_ini_substitutes_placeholders_in_generated_lines():
    """summarypages-arguments is written from the raw template settings, so it
    still carries __WORKING_DIRECTORY__ when the substitution runs too early."""
    module = load_submit_runs_real_data_module()
    ini_template = "\n".join(
        [
            "accounting-user=old",
            "queue=None",
            "create-summary=False",
            "environment-variables={}",
            "summarypages-arguments=None",
            "sampler-kwargs={'nlive': 2000}",
            "likelihood-type=old",
            "extra-likelihood-kwargs=old",
            "waveform-approximant=old",
            "minimum-frequency=20",
            "",
        ]
    )
    template_settings = dict(
        minimum_frequency={"H1": 20.0, "waveform": 10.0},
        maximum_frequency=448.0,
        reference_frequency=10.0,
        waveform_approximant="IMRPhenomXPHM",
        spline_calibration_envelope_dict={"H1": "__WORKING_DIRECTORY__/calib/H1.txt"},
        psd_dict={"H1": "__WORKING_DIRECTORY__/psds/H1.dat"},
        sampler_kwargs={"nlive": 2000},
    )

    rendered = module.render_ini(
        ini_template,
        hypothesis="gaussian",
        label="label",
        outdir="out",
        webdir="web",
        prior_file=Path("prior.prior"),
        band_count=1,
        detector_dependent_nu=False,
        working_directory=Path("/base/dir"),
        accounting_user="acct",
        container_image=None,
        require_epnfs=False,
        maxmcmc=None,
        condor_job_priority=10,
        template_settings=template_settings,
        sine_gaussian_config=type(
            "Config",
            (),
            dict(enabled=False, total_components=0),
        )(),
    )

    assert "__WORKING_DIRECTORY__" not in rendered
    assert "/base/dir/psds/H1.dat" in rendered
    # The template omits condor-job-priority, so it must be appended.
    assert "condor-job-priority=10" in rendered.splitlines()


def test_resolve_spin_taylor_approximant_maps_to_prec_version():
    module = load_submit_runs_real_data_module()

    assert module.resolve_spin_taylor_approximant("IMRPhenomXPNR") == (
        "IMRPhenomXPNR",
        None,
    )
    assert module.resolve_spin_taylor_approximant("IMRPhenomXPHM_SpinTaylor") == (
        "IMRPhenomXPHM",
        {"PhenomXPrecVersion": 320, "PhenomXPFinalSpinMod": 2},
    )


@pytest.mark.parametrize(
    ("approximant", "expected_waveform_minimum"),
    [
        ("IMRPhenomXPNR", 10.0),
        ("IMRPhenomXPHM", 20.0),
        ("IMRPhenomXPHM_SpinTaylor", 10.0),
    ],
)
def test_tuned_angle_model_clamps_waveform_minimum_frequency(
    monkeypatch,
    tmp_path,
    approximant,
    expected_waveform_minimum,
):
    module = load_submit_runs_real_data_module()
    ini_dir = tmp_path / "ini"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(SCRIPT_PATH),
            "--event",
            "GW231123",
            "--likelihood",
            "gaussian",
            "--waveform-approximant",
            approximant,
            "--no-container",
            "--dry-run",
            "--ini-dir",
            str(ini_dir),
            "--prior-dir",
            str(tmp_path / "prior"),
            "--home-dir",
            str(tmp_path),
        ],
    )

    assert module.main() == 0
    ini_text = next(ini_dir.glob("*.ini")).read_text(encoding="utf-8")
    minimum_frequency = ast.literal_eval(
        next(
            line.split("=", 1)[1]
            for line in ini_text.splitlines()
            if line.startswith("minimum-frequency=")
        )
    )
    assert minimum_frequency["waveform"] == expected_waveform_minimum


def test_main_creates_summarypages_without_recalib_parameters_by_default(
    monkeypatch, tmp_path
):
    module = load_submit_runs_real_data_module()
    ini_dir = tmp_path / "ini"
    prior_dir = tmp_path / "prior"
    outdir_base = tmp_path / "out"
    webdir_base = tmp_path / "web"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(SCRIPT_PATH),
            "--event",
            "GW231123",
            "--likelihood",
            "gaussian",
            "--dry-run",
            "--ini-dir",
            str(ini_dir),
            "--prior-dir",
            str(prior_dir),
            "--outdir-base",
            str(outdir_base),
            "--webdir-base",
            str(webdir_base),
        ],
    )

    assert module.main() == 0

    ini_text = next(ini_dir.glob("*.ini")).read_text(encoding="utf-8")
    summary_line = next(
        line for line in ini_text.splitlines()
        if line.startswith("summarypages-arguments=")
    )
    summary_arguments = ast.literal_eval(summary_line.split("=", 1)[1])
    assert "create-summary=True\n" in ini_text
    # Naming the page after the run directory keeps pesummary's
    # '<label>_<label>_<parameter>.html' names inside the 255 byte limit.
    outdir_line = next(
        line for line in ini_text.splitlines() if line.startswith("outdir=")
    )
    assert summary_arguments["labels"] == [Path(outdir_line.split("=", 1)[1]).name]
    assert summary_arguments["ignore_parameters"] == ["recalib*"]
    assert summary_arguments["disable_expert"] is True
    assert summary_arguments["calibration"] == {
        "H1": "/home/pe.o4/GWTC4-fogg/project/working/S231123cg/get-data/calibration/H1.txt",
        "L1": "/home/pe.o4/GWTC4-fogg/project/working/S231123cg/get-data/calibration/L1.txt",
    }


def test_main_student_range_writes_single_gaussian_run_without_n_suffix(
    monkeypatch, tmp_path
):
    module = load_submit_runs_real_data_module()
    ini_dir = tmp_path / "ini"
    prior_dir = tmp_path / "prior"
    outdir_base = tmp_path / "out"
    webdir_base = tmp_path / "web"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(SCRIPT_PATH),
            "--event",
            "GW231123",
            "--likelihood",
            "student",
            "--range",
            "--num-frequency-bands",
            "4",
            "--dry-run",
            "--ini-dir",
            str(ini_dir),
            "--prior-dir",
            str(prior_dir),
            "--outdir-base",
            str(outdir_base),
            "--webdir-base",
            str(webdir_base),
        ],
    )

    assert module.main() == 0

    gaussian_ini_paths = sorted(ini_dir.glob("*_gaussian*.ini"))
    student_ini_paths = sorted(ini_dir.glob("*_t_student*.ini"))

    assert [path.name for path in gaussian_ini_paths] == ["GW231123_gaussian.ini"]
    assert len(student_ini_paths) == 4
    assert sorted(path.name for path in student_ini_paths) == [
        "GW231123_t_student_N1.ini",
        "GW231123_t_student_N2.ini",
        "GW231123_t_student_N3.ini",
        "GW231123_t_student_N4.ini",
    ]

    gaussian_ini = gaussian_ini_paths[0].read_text(encoding="utf-8")
    assert "gaussian_N" not in gaussian_ini


def test_sg_snr_partition_keeps_physical_prior(monkeypatch, tmp_path):
    module = load_submit_runs_real_data_module()
    monkeypatch.setattr(sys, "argv", [
        str(SCRIPT_PATH), "--event", "GW231123", "--likelihood", "gaussian",
        "--num-sine-gaussians", "1", "--sg-integration", "joint",
        "--sg-partition", "snr", "--sg-bounds", "24", "inf", "--dry-run",
        "--ini-dir", str(tmp_path), "--prior-dir", str(tmp_path),
        "--home-dir", str(tmp_path),
    ])
    assert module.main() == 0
    ini, = tmp_path.glob("*.ini")
    prior, = tmp_path.glob("*.prior")
    assert "sine_gaussian_0_hrss = LogUniform" in prior.read_text()
    assert "'sg_partition': 'snr', 'sg_lower': 24.0" in ini.read_text()
    assert "sg_upper" not in ini.read_text()
