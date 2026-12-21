"""Exercise the Settings attribute-style proxy over SCFSolver.

These checks are independent of PySCF and the Fock builder -- they
only touch the catalog dispatch and the underlying set/get façade.
"""

import numpy as np
import pytest

from openorbital import SCFSolver, Settings


@pytest.fixture
def solver():
    def fock_builder(orbitals_occs):
        # Not called in these tests; just needs to be a valid callable.
        raise RuntimeError("fock builder should not be invoked here")

    return SCFSolver(
        number_of_blocks_per_particle_type=np.array([1], dtype=np.uintp),
        maximum_occupation=np.array([2.0]),
        number_of_particles=np.array([2.0]),
        fock_builder=fock_builder,
        block_descriptions=["s"],
    )


def test_options_catalog_nonempty():
    catalog = SCFSolver.options()
    assert len(catalog) > 0
    for entry in catalog:
        assert entry.type in ("real", "int", "string")


def test_settings_roundtrip_real(solver):
    solver.settings.convergence_threshold = 1e-9
    assert solver.settings.convergence_threshold == pytest.approx(1e-9)


def test_settings_roundtrip_int(solver):
    solver.settings.maximum_iterations = 33
    assert solver.settings.maximum_iterations == 33


def test_settings_roundtrip_string(solver):
    solver.settings.error_norm = "fro"
    assert solver.settings.error_norm == "fro"


# A real-valued setting accepts a Python int. Nothing distinguishes 0
# from 0.0 as a number, and several real-valued settings document an
# integer sentinel -- 0 turns the noise floor off, -1 opts out of the
# Aufbau convergence check -- so these are the values a caller is most
# likely to type, and routing by the type of the value rather than by
# the catalog is what rejects them.
@pytest.mark.parametrize(
    "key,value",
    [
        ("noise_safety_factor", 0),
        ("aufbau_convergence_threshold", -1),
        ("convergence_threshold", 0),
    ],
)
def test_set_real_accepts_int(solver, key, value):
    solver.set(key, value)
    assert solver.get_real(key) == pytest.approx(float(value))


@pytest.mark.parametrize(
    "key,value",
    [
        ("noise_safety_factor", 0),
        ("aufbau_convergence_threshold", -1),
    ],
)
def test_settings_attribute_real_accepts_int(solver, key, value):
    setattr(solver.settings, key, value)
    assert getattr(solver.settings, key) == pytest.approx(float(value))


def test_set_int_still_routes_to_int(solver):
    # The catalog, not the value, decides: an int-valued setting given an
    # int still reaches the integer setter.
    solver.set("maximum_iterations", 17)
    assert solver.get_int("maximum_iterations") == 17
    solver.settings.maximum_iterations = 19
    assert solver.settings.maximum_iterations == 19


def test_settings_methods_uppercase(solver):
    # Stored form is canonical uppercase, per the C++-side normaliser.
    solver.settings.methods = "oda + cg"
    assert solver.settings.methods == "ODA + CG"


def test_settings_bool_via_int(solver):
    solver.settings.frozen_occupations = 1
    assert solver.settings.frozen_occupations == 1
    solver.settings.frozen_occupations = 0
    assert solver.settings.frozen_occupations == 0


def test_settings_readonly_diagnostic_rejects_write(solver):
    with pytest.raises(AttributeError, match="read-only"):
        solver.settings.noise_floor = 1e-6


def test_settings_unknown_name_raises(solver):
    with pytest.raises(AttributeError, match="Unknown solver setting"):
        _ = solver.settings.not_a_real_setting
    with pytest.raises(AttributeError, match="Unknown solver setting"):
        solver.settings.also_not_a_setting = 1.0


def test_dir_lists_catalog(solver):
    keys = dir(solver.settings)
    catalog_keys = [o.key for o in SCFSolver.options()]
    assert sorted(catalog_keys) == keys


def test_settings_class_direct_use(solver):
    # Callers who want a wrapper without going through .settings
    # can construct one directly.
    s = Settings(solver)
    s.convergence_threshold = 5e-8
    assert s.convergence_threshold == pytest.approx(5e-8)


def test_settings_str_covers_catalog(solver):
    text = str(solver.settings)
    for entry in SCFSolver.options():
        assert entry.key in text, "%r missing from settings dump" % entry.key


def test_settings_as_string_matches_str(solver):
    assert solver.settings_as_string() == str(solver.settings)


def test_citation_names_paper():
    text = SCFSolver.citation()
    assert "Lehtola" in text
    assert "10.1021/acs.jpca.5c02110" in text
    assert "J. Phys. Chem. A" in text


def test_logger_receives_run_messages():
    # A trivial fixed-point problem: the Fock is always -I, so the
    # first orbital diagonalisation already gives the fixed point.
    # One Fock evaluation is enough to trip the iteration + converged
    # banners.
    fock = np.eye(2) * -1.0

    def fock_builder(orbitals_occs):
        return (0.0, [fock])

    solver = SCFSolver(
        number_of_blocks_per_particle_type=np.array([1], dtype=np.uintp),
        maximum_occupation=np.array([2.0]),
        number_of_particles=np.array([2.0]),
        fock_builder=fock_builder,
        block_descriptions=["s"],
    )
    solver.initialize_with_fock([fock])

    captured = []

    def sink(level, msg):
        captured.append((level, msg))

    solver.logger(sink)
    assert solver.has_logger()
    solver.settings.verbosity = 5
    solver.settings.maximum_iterations = 3
    solver.run()

    assert any("Iteration" in m for _, m in captured), (
        "no iteration banner captured; got: %r" % captured
    )
    assert any("Converged" in m for _, m in captured), (
        "no converged banner captured; got: %r" % captured
    )
    for level, _ in captured:
        assert level <= 5, "level %d slipped through verbosity 5" % level

    solver.logger(None)
    assert not solver.has_logger()
