"""recipes/espnet/local/prepare_data.sh and run_c2dst.sh stage 1, shell logic only (CPU, no
download, no ESPnet): stand-ins for db.sh, utils/parse_options.sh, local/data.sh and spk.sh."""
import os
import re
import shutil
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")

PARSE_OPTIONS = r'''while [ $# -gt 0 ]; do
    case "$1" in
        --*) name=${1#--}; name=${name//-/_}; eval "${name}=\"\$2\""; shift 2 ;;
        *) break ;;
    esac
done
'''
# writes the lists where ESPnet's egs2/voxceleb/spk1/local/data.sh writes them
DATA_SH = r'''#!/usr/bin/env bash
echo "data.sh $*" >> calls.log
. ./db.sh
mkdir -p data/voxceleb2_dev
for x in musan_music musan_noise musan_speech rirs; do
    n=2
    [ "${x}" != "${STUB_EMPTY:-}" ] || n=0
    [ "${x}" != "${STUB_SHORT:-}" ] || n=1
    for i in $(seq ${n}); do echo "/aug/${x}/${i}.wav"; done > "${VOXCELEB}/${x}.scp"
done
'''
SPK_SH = '#!/usr/bin/env bash\necho "spk.sh $*" >> calls.log\n'
NUMS = ("--num_trials_o", "1", "--num_musan_music", "2", "--num_musan_noise", "2",
        "--num_musan_speech", "2", "--num_rirs", "2")
LISTS = ("musan_music.scp", "musan_noise.scp", "musan_speech.scp", "rirs.scp")


def _write(path, text, mode=0o644):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(mode)


@pytest.fixture
def egs(tmp_path):
    e, vox = tmp_path / "spk1", tmp_path / "vox"
    _write(e / "db.sh", f"VOXCELEB={vox}\n")
    _write(e / "utils/parse_options.sh", PARSE_OPTIONS)
    _write(e / "local/data.sh", DATA_SH, 0o755)
    _write(e / "spk.sh", SPK_SH, 0o755)
    shutil.copytree(os.path.join(ROOT, "recipes/espnet/local"), e / "local/c2dst")
    shutil.copy(os.path.join(ROOT, "recipes/espnet/run_c2dst.sh"), e)
    for d in ("voxceleb1/dev", "voxceleb1/test", "voxceleb2/dev"):
        _write(vox / d / "id1/vid/00001.wav", "x")
    _write(vox / "veri_test2.txt", "1 id1/vid/00001.wav id1/vid/00001.wav\n")
    return e, vox


def _run(e, *cmd, **env):
    return subprocess.run(cmd, cwd=e, env=dict(os.environ, **env), capture_output=True, text=True,
                          timeout=60)


def _calls(e):
    return (e / "calls.log").read_text().splitlines() if (e / "calls.log").exists() else []


def test_lists_copied_to_data_and_rerun(egs):
    e, vox = egs
    for _ in range(2):
        r = _run(e, "local/c2dst/prepare_data.sh", *NUMS)
        assert r.returncode == 0, r.stderr
        for f in LISTS:
            assert (e / "data" / f).read_text() == (vox / f).read_text() != ""
    # stage 1 of the stock script fails when it runs a second time
    assert _calls(e) == [f"data.sh --data_dir_prefix {vox} --stage 3"] * 2


@pytest.mark.parametrize("part", ["voxceleb1/dev", "voxceleb1/test", "voxceleb2/dev"])
@pytest.mark.parametrize("ext", ["m4a", "flac", None])
def test_no_wav_stops_before_data_sh(egs, part, ext):
    e, vox = egs
    if ext is None:
        shutil.rmtree(vox / part)
    else:
        os.rename(vox / part / "id1/vid/00001.wav", vox / part / f"id1/vid/00001.{ext}")
    r = _run(e, "local/c2dst/prepare_data.sh")
    assert r.returncode == 1
    assert f"no .wav file in {vox}/{part}" in r.stderr and "<speaker>/<video>" in r.stderr
    assert _calls(e) == []


def test_empty_list_stops(egs):
    e, _ = egs
    r = _run(e, "local/c2dst/prepare_data.sh", *NUMS, STUB_EMPTY="rirs")
    assert r.returncode == 1 and "rirs.scp is missing or empty" in r.stderr
    assert not any((e / "data" / f).exists() for f in LISTS)


@pytest.mark.parametrize("short,folder,archive", [
    ("musan_music", "musan", "musan.tar.gz"), ("musan_noise", "musan", "musan.tar.gz"),
    ("musan_speech", "musan", "musan.tar.gz"), ("rirs", "RIRS_NOISES", "rirs_noises.zip")])
def test_incomplete_extraction_stops(egs, short, folder, archive):
    e, vox = egs
    for f in ("musan/music/1.wav", "RIRS_NOISES/1.wav", "musan.tar.gz", "rirs_noises.zip"):
        _write(vox / f, "x")
    _write(e / "data" / f"{short}.scp", "earlier\n")
    r = _run(e, "local/c2dst/prepare_data.sh", *NUMS, STUB_SHORT=short)
    assert r.returncode == 1, r.stderr
    assert f"{short}.scp has 1 files, expected 2" in r.stderr
    assert f"{vox}/{folder}:" in r.stderr and f"{vox}/{archive}" in r.stderr
    assert sorted(os.listdir(e / "data")) == [f"{short}.scp", "voxceleb2_dev"]
    assert (e / "data" / f"{short}.scp").read_text() == "earlier\n"
    assert (vox / "musan/music/1.wav").exists() and (vox / archive).exists()


def test_official_numbers_are_the_default(egs):
    """Counted in musan.tar.gz, rirs_noises.zip and the cleaned veri_test2.txt."""
    e, vox = egs
    r = _run(e, "local/c2dst/prepare_data.sh")
    assert r.returncode == 1 and "has 1 trials, expected 37611" in r.stderr and _calls(e) == []
    want = {"musan_music": 660, "musan_noise": 930, "musan_speech": 426, "rirs": 40000}
    for i, (name, n) in enumerate(want.items()):
        r = _run(e, "local/c2dst/prepare_data.sh", *NUMS[:2 + 2 * i])
        assert r.returncode == 1 and f"{name}.scp has 2 files, expected {n};" in r.stderr


def test_trials_are_counted(egs):
    e, vox = egs
    r = _run(e, "local/c2dst/prepare_data.sh", "--num_trials_o", "2", *NUMS[2:])
    assert r.returncode == 1 and "veri_test2.txt has 1 trials, expected 2" in r.stderr
    assert "--num_trials_o" in r.stderr and _calls(e) == [] and not (e / "data").exists()


@pytest.mark.parametrize("target", ["other", "voxceleb"])
def test_links_in_data_are_replaced_not_followed(egs, target):
    e, vox = egs
    (e / "data").mkdir()
    for f in LISTS:
        t = vox / f if target == "voxceleb" else e / "mine" / f
        _write(t, "mine\n")
        (e / "data" / f).symlink_to(t)
    r = _run(e, "local/c2dst/prepare_data.sh", *NUMS)
    assert r.returncode == 0, r.stderr
    for f in LISTS:
        assert not (e / "data" / f).is_symlink()
        assert (e / "data" / f).read_text() == (vox / f).read_text() != "mine\n"
        if target == "other":
            assert (e / "mine" / f).read_text() == "mine\n"
    assert not [n for n in os.listdir(e / "data") if n.startswith(".")]


def test_positional_argument_is_refused(egs):
    r = _run(egs[0], "local/c2dst/prepare_data.sh", "x")
    assert r.returncode == 2 and _calls(egs[0]) == []


def test_stage1_prepares_then_calls_spk_sh_from_stage_2(egs):
    e, _ = egs
    p = e / "local/c2dst/prepare_data.sh"  # run_c2dst.sh calls it without options
    text = p.read_text()
    for opt, n in zip(NUMS[::2], NUMS[1::2]):
        text = re.sub(rf"(?m)^{opt[2:]}=.*$", f"{opt[2:]}={n}", text)
    p.write_text(text)
    r = _run(e, "./run_c2dst.sh", "--stage", "1", "--stop_stage", "1")
    assert r.returncode == 0, r.stderr
    calls = _calls(e)
    assert len(calls) == 2 and calls[0].startswith("data.sh ")
    assert "--stage 2 --stop_stage 5" in calls[1]


def test_stage1_stops_when_preparation_fails(egs):
    e, vox = egs
    shutil.rmtree(vox / "voxceleb2")
    r = _run(e, "./run_c2dst.sh", "--stage", "1", "--stop_stage", "1")
    assert r.returncode == 1 and _calls(e) == []


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
