"""Build and summarize the English A011 block-6 follow-up.

From the repo root, run `python -m autoresearch.a011_block6 build`, then
submit and fetch A011_block6EN and A011_block6EN_f45 with kaggle/ark.py.
Run `python -m autoresearch.a011_block6 report` once both have been fetched.
"""

import argparse
import inspect
import json
from pathlib import Path
from statistics import mean

from autoresearch.kaggle import ark

ARCHIVE = "b305262"
BASE = "A011_whisperProbeEN"
FOLLOWUP = "A011_block6EN"


def install_block6():
    """Run inside the archived A011 source tree."""
    import torch
    import transformers
    from mtkd4ser.models import FrozenSpeechProbe

    @torch.no_grad()
    def block6_frames(self, waveforms, attention_mask):
        encoder = self.encoder
        assert self.whisper_frontend is None and encoder.config.model_type == "wav2vec2"
        assert len(encoder.encoder.layers) == 12 and not encoder.training
        captured = []

        def capture(_module, _inputs, output):
            captured.append(output[0] if isinstance(output, tuple) else output)

        first_batch = not getattr(self, "_verified_block6", False)
        hook = encoder.encoder.layers[5].register_forward_hook(capture)
        try:
            outputs = encoder(waveforms, attention_mask=attention_mask,
                              output_hidden_states=first_batch)
        finally:
            hook.remove()
        (frames,) = captured
        assert frames.shape == outputs.last_hidden_state.shape
        if first_batch:
            assert len(outputs.hidden_states) == 13
            torch.testing.assert_close(frames, outputs.hidden_states[6], rtol=0, atol=0)
            torch.testing.assert_close(outputs.last_hidden_state, outputs.hidden_states[12],
                                       rtol=0, atol=0)
            print(f"[block6] verified state 6 against encoder.layers[5]; "
                  f"state 12 equals last_hidden_state; shape={tuple(frames.shape)}; "
                  f"checkpoint_revision={getattr(encoder.config, '_commit_hash', None)}; "
                  f"transformers={transformers.__version__}")
            self._verified_block6 = True
        mask = encoder._get_feature_vector_attention_mask(frames.shape[1], attention_mask)
        return frames, mask

    FrozenSpeechProbe._frames = block6_frames


def build():
    wrapper = inspect.getsource(install_block6) + "\ninstall_block6()\nfrom main import main\nmain()\n"
    for suffix in ("", "_f45"):
        old, new = BASE + suffix, FOLLOWUP + suffix
        original = Path(ark.BUILD, old)
        spec = json.loads((original / "ark.json").read_text())
        assert spec["commit"] == ARCHIVE
        jobs = [(name.replace(BASE, FOLLOWUP, 1), args)
                for name, args in spec["jobs"] if "_ControlF" in name]
        main_args = []
        for name, args in jobs:
            main_args.extend(["@@" + name.removeprefix(new + "_"), *args])
        slug = "mtkd4ser-a011-block6-en" + ("-f45" if suffix else "")
        ark.build(argparse.Namespace(run=new, main_args=main_args, budget=0,
                                     lock=False, lane=1, slug=slug, phase="A", attach=[]),
                  ref=ARCHIVE)
        path = Path(ark.BUILD, new, "run.py")
        script = path.read_text()
        entry = 'if not os.environ.get("ARK_SKIP_PIP"):'
        assert script.count(entry) == 1 and script.count('"main.py"') == 1
        script = script.replace(entry, f'with open(f"{{CODE}}/block6.py", "w") as f:\n'
                                f'    f.write({wrapper!r})\n' + entry)
        script = script.replace('"main.py"', '"block6.py"')
        compile(script, str(path), "exec")
        path.write_text(script)
        meta_path = path.with_name("kernel-metadata.json")
        meta = json.loads(meta_path.read_text())
        old_meta = json.loads((original / meta_path.name).read_text())
        assert meta["machine_shape"] == old_meta["machine_shape"]
        meta["dataset_sources"] = [source for source in old_meta["dataset_sources"]
                                   if "phase1-arrow" in source]
        assert len(meta["dataset_sources"]) == 1
        meta_path.write_text(json.dumps(meta, indent=2) + "\n")


def result(run, tag):
    root = Path(ark.RUNS, run)
    job = f"{run}_{tag}"
    summary = json.loads((root / "ark_summary.json").read_text())
    assert summary["commit"] == ARCHIVE and summary["returncode"][job] == 0
    return json.loads((root / "ckpt" / "results" / f"{job}.json").read_text())


def report():
    print("Fold  Dev speaker   n     Block 6    Block 12   Whisper   B6-B12 (pp)")
    rows = []
    for fold in range(1, 6):
        suffix = "_f45" if fold >= 4 else ""
        arms = [result(FOLLOWUP + suffix, f"ControlF{fold}"),
                result(BASE + suffix, f"ControlF{fold}"),
                result(BASE + suffix, f"WhisperF{fold}")]
        keys = set(arms[0]["config"]) - {"RUN_NAME", "BACKBONE"}
        settings = [{key: arm["config"][key] for key in keys} for arm in arms]
        assert settings[0] == settings[1] == settings[2]
        labels = [arm["dev_predictions"]["y_true"] for arm in arms]
        assert labels[0] == labels[1] == labels[2]
        for arm, truth in zip(arms, labels):
            pred = arm["dev_predictions"]["y_pred"]
            assert len(truth) == len(pred) == arm["dev"]["n"] and set(truth) == set(range(4))
            ur = mean(mean(t == p for t, p in zip(truth, pred) if t == label)
                      for label in range(4))
            assert abs(ur - arm["dev"]["UR"]) < 1e-12
        b6, b12, whisper = [100 * arm["dev"]["UR"] for arm in arms]
        rows.append((b6, b12, whisper, b6 - b12))
        speaker = f"Ses{fold % 5 + 1:02d}_F"
        print(f"{fold:>4}  {speaker:>11} {len(labels[0]):>4}  "
              f"{b6:>9.2f}  {b12:>9.2f}  {whisper:>8.2f}  {b6 - b12:>+11.2f}")
    b6, b12, whisper, delta = map(mean, zip(*rows))
    print(f"Mean {'':>16} {b6:>9.2f}  {b12:>9.2f}  {whisper:>8.2f}  {delta:>+11.2f}")
    print(f"Block 6 wins {sum(row[-1] > 0 for row in rows)}/{len(rows)} folds")
    print(f"Whisper lead: {whisper-b12:.2f} pp over block 12, {whisper-b6:.2f} pp over block 6")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build", "report"))
    {"build": build, "report": report}[parser.parse_args().command]()
