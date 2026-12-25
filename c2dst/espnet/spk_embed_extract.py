"""espnet2.bin.spk_embed_extract with the C2D-ST classes registered and the
ESPnet 202402 extractor (same arguments; also accepts a plain wav.scp).

    python -m c2dst.espnet.spk_embed_extract --config conf/c2dst/decode_full.yaml \
        --spk_train_config exp/<exp>/config.yaml --spk_model_file exp/<exp>/latest.pth \
        --data_path_and_name_and_type dump/raw/voxceleb1_test/wav.scp,speech,sound \
        --shape_file dump/raw/voxceleb1_test/wav.scp --valid_batch_type unsorted \
        --fold_length 120000 --output_dir exp/<exp>/embed --use_preprocessor true --ngpu 1

Embeddings go to <output_dir>/<name>_embeddings.npz (utterance id -> raw embedding),
where <name> is the directory of the first data file (``voxceleb1_test`` above);
the stock main merges the per-rank embeddings<rank>.npz into it and deletes them.
Before it starts, the launcher stops when
  * the config has the C2D-ST encoder and --spk_model_file does not load strictly into its
    model (ESPnet loads non-strictly: a training checkpoint or keys with another prefix
    would give embeddings of the initial weights);
  * --output_dir already holds embeddings*.npz: ESPnet would merge them into the result.
    They are the unmerged files of a run that did not finish, or raw outputs of another tool;
  * --output_dir has one of the characters * ? [ : ESPnet collects embeddings*.npz with it as
    a glob pattern, which can match, merge and delete files of another directory.
With --ngpu > 1 ESPnet spawns one process per GPU; each starts a fresh
interpreter, so the worker below registers the C2D-ST classes again.
"""
import glob
from pathlib import Path

import torch
import yaml

from c2dst.espnet import install_extract_embed, register


def _worker(args):
    register()
    install_extract_embed()
    import espnet2.bin.spk_embed_extract as stock

    # In a spawned process the module is freshly imported, so extract_embed is
    # the stock one; in the launching process main() kept it under another name.
    return getattr(stock, "_c2dst_stock_extract_embed", stock.extract_embed)(args)


def _check_inputs(args):
    """Stop (SystemExit) before the extraction for the cases of the module docstring."""
    if glob.has_magic(args.output_dir):
        raise SystemExit(f"--output_dir {args.output_dir} has one of the characters * ? [ : ESPnet "
                         "reads it as a pattern when it merges and deletes embeddings*.npz, and "
                         "could take files of another directory; use a path without them")
    old = sorted(Path(p).name for p in glob.glob(args.output_dir + "/embeddings*.npz"))
    if old:
        raise SystemExit(f"{args.output_dir} already holds {', '.join(old)}, which ESPnet would "
                         "merge into the new embeddings; delete them or use a new --output_dir")
    if args.spk_model_file is None:
        return
    config = args.spk_train_config  # None: ESPnet reads the config.yaml next to the model file
    if config is None:
        config = Path(args.spk_model_file).parent / "config.yaml"
    with open(config, encoding="utf-8") as f:
        encoder = yaml.safe_load(f).get("encoder")
    if str(encoder or "").lower() != "redimnat1_encoder":
        return
    try:
        _load_strictly(args.spk_model_file, config)
    except Exception as e:
        raise SystemExit(f"{args.spk_model_file} does not load strictly into the model of "
                         f"{config}: {type(e).__name__}: {e}") from e


def _load_strictly(model_file, config):
    """Raise unless the file has exactly the tensors of the model that ESPnet builds from
    ``config`` (any registered loss, pooling, ...).  The loss may be absent as a whole: the
    embeddings do not use it, and the released inference weights leave it out."""
    from espnet2.tasks.spk import SpeakerTask

    model, _ = SpeakerTask.build_model_from_file(str(config), None, "cpu")
    state = torch.load(model_file, map_location="cpu", weights_only=True)
    for key in ("module", "state_dict"):  # deepspeed, lightning: as ESPnet's loader
        if key in state:
            state = state[key]
    if not any(k.startswith("loss.") for k in state):
        state = {**state, **{k: v for k, v in model.state_dict().items()
                             if k.startswith("loss.")}}
    model.load_state_dict(state, strict=True)


def main(cmd=None):
    register()
    install_extract_embed()
    import espnet2.bin.spk_embed_extract as stock

    if not hasattr(stock, "_c2dst_stock_extract_embed"):
        stock._c2dst_stock_extract_embed = stock.extract_embed
        stock.extract_embed = _worker
    _check_inputs(stock.get_parser().parse_args(cmd))
    stock.main(cmd)


if __name__ == "__main__":
    main()
