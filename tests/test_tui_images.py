"""Tests for harness image probing/building (fake docker runner only)."""

from __future__ import annotations

from pathlib import Path

from factory.tui import images


class _Result:
    def __init__(self, stdout="", returncode=0, stderr=""):
        self.stdout = stdout
        self.returncode = returncode
        self.stderr = stderr


def _runner_factory(behaviour):
    calls: list[list[str]] = []

    def _run(cmd):
        argv = list(cmd)
        calls.append(argv)
        return behaviour(argv)

    _run.calls = calls
    return _run


def test_dockerfile_for_known_and_unknown_family(tmp_path):
    root = Path(__file__).resolve().parent.parent
    assert images.dockerfile_for("kyutai-stt") == root / "engines" / "kyutai-stt" / "Dockerfile"
    assert images.dockerfile_for("nope", repo_root=tmp_path) is None


def test_image_present_true_false_unavailable():
    assert images.image_present("img:tag", _runner_factory(lambda a: _Result())) is True
    assert images.image_present("img:tag",
                                 _runner_factory(lambda a: _Result(returncode=1))) is False
    assert images.image_present(None, _runner_factory(lambda a: _Result())) is None

    def _boom(_cmd):
        raise FileNotFoundError("no docker")

    assert images.image_present("img:tag", _boom) is None

    def _err(_cmd):
        raise OSError("daemon down")

    assert images.image_present("img:tag", _err) is False


def test_build_image_argv_and_no_cache(tmp_path):
    dockdir = tmp_path / "engines" / "kyutai-stt"
    dockdir.mkdir(parents=True)
    (dockdir / "Dockerfile").write_text("FROM scratch\n")
    runner = _runner_factory(lambda a: _Result(stdout="ok built"))
    result = images.build_image("kyutai-stt", "engines/kyutai-stt",
                                repo_root=tmp_path, runner=runner)
    assert result["family"] == "kyutai-stt"
    argv = runner.calls[-1]
    assert argv[:2] == ["docker", "build"]
    assert "-f" in argv and "kyutai-stt" in argv[argv.index("-f") + 1]
    assert "-t" in argv and argv[argv.index("-t") + 1] == "engines/kyutai-stt"
    assert "--no-cache" not in argv
    assert argv[-1] == str(tmp_path)

    runner2 = _runner_factory(lambda a: _Result(stdout="ok"))
    result = images.build_image("kyutai-stt", "engines/kyutai-stt",
                                repo_root=tmp_path, no_cache=True, runner=runner2)
    assert result["ok"] is True
    assert "--no-cache" in runner2.calls[-1]


def test_build_image_failures_are_dicts(tmp_path):
    (tmp_path / "engines" / "ghost").mkdir(parents=True)
    assert images.build_image("ghost", "engines/ghost",
                              repo_root=tmp_path)["ok"] is False  # no Dockerfile
    root = Path(__file__).resolve().parent.parent
    missing = images.build_image("kyutai-stt", None, repo_root=root)
    assert missing["ok"] is False

    def _rc1(_cmd):
        return _Result(stderr="build exploded", returncode=1)

    result = images.build_image("kyutai-stt", "engines/kyutai-stt",
                                repo_root=root, runner=_rc1)
    assert result["ok"] is False and result["error"] == "build exploded"

    def _boom(_cmd):
        raise OSError("daemon down")

    assert images.build_image("kyutai-stt", "engines/kyutai-stt",
                              repo_root=root, runner=_boom)["ok"] is False
