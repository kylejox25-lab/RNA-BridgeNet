import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from types import SimpleNamespace

import run
from dataloader import TARGETS, ERRORS
from model import mlp
from model.pretrain import head_name, load_head, resolve_head
from stacking import ClusterRidge, read_oof


class TinyEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Embedding(4, 256)

    def forward(self, x):
        return self.embed(x)


class PipelineTest(unittest.TestCase):
    def test_heads_are_files(self):
        self.assertIs(load_head("model.mlp"), mlp.Model)
        self.assertEqual(head_name("model.mlp"), "mlp")
        path = Path(__file__).parent / "model" / "linear.py"
        self.assertEqual(head_name(str(path)), "linear")
        self.assertEqual(resolve_head(str(path)), str(path.resolve()))
        self.assertEqual(load_head(str(path)).__name__, "Model")
        with tempfile.TemporaryDirectory() as temp:
            argv = ["run.py", "--stage", "train", "--output-dir", temp,
                    "--heads", "model.linear", str(path.parent / "mlp.py"),
                    "--head-options", json.dumps({str((path.parent / "mlp.py").resolve()): {"hidden": 8}})]
            with patch.object(sys, "argv", argv):
                 args, config, _ = run.arguments("train")
            self.assertEqual(args.heads, ["model.linear", str((path.parent / "mlp.py").resolve())])
            self.assertEqual(args.head_options[str((path.parent / "mlp.py").resolve())], {"hidden": 8})
            self.assertEqual(str(args.dirs[str((path.parent / "mlp.py").resolve())]),
                             str(Path(temp).resolve() / "mlp"))

    def test_dynamic_weights(self):
        rng = np.random.default_rng(42)
        names = ["linear", "cnn", "gnn"]
        x = rng.normal(0, .1, (600, 3))
        x[:300] += [0., .7, .4]
        x[300:] += [5., 3., 4.]
        y = np.where(x[:, 0] > 2, x[:, 2], x[:, 0])
        args = SimpleNamespace(seed=42, clusters=2, ridge_alpha=.001)
        train = np.arange(len(x)) % 3 != 0
        ridge = Ridge(alpha=args.ridge_alpha).fit(x[train], y[train])
        local = ClusterRidge(x[train], y[train], np.flatnonzero(train), ridge, args, names)
        pred = local.predict(x[~train].astype("f"))
        self.assertLess(np.mean((pred - y[~train])**2), np.mean((ridge.predict(x[~train]) - y[~train])**2) * .1)
        self.assertTrue(all(not p["fallback"] for p in local.profile))
        small = ClusterRidge(x, y, np.zeros(len(x)), ridge, args, names)
        np.testing.assert_allclose(small.predict(x), ridge.predict(x))

    def test_pipeline(self):
        torch.set_num_threads(2)
        rng = np.random.default_rng(43)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            out = root / "results"
            (root / "bpps").mkdir()
            (root / "cache").mkdir()
            weight = root / "tiny.pt"
            weight.touch()

            def sample(i, n):
                key = f"id_{i}"
                seq = "".join(rng.choice(list("ACGU"), size=n))
                np.save(root / "bpps" / (key + ".npy"), np.eye(n, dtype="f"))
                np.save(root / "cache" / (key + ".npy"), rng.normal(size=(n, 768)).astype("f"))
                return dict(id=key, sequence=seq, seq_length=n, structure="." * n)

            rows = [sample(i, 107) for i in range(10)]
            for row in rows:
                row.update(SN_filter=1, signal_to_noise=3.)
                for col in TARGETS + ERRORS:
                    row[col] = rng.uniform(.1, 1, 68).tolist()
            test = [sample(10, 107), sample(11, 130)]
            for name, data in [("train", rows), ("test", test)]:
                (root / f"{name}.json").write_text("".join(json.dumps(r) + "\n" for r in data))
            ids = [f"{r['id']}_{i}" for r in test for i in range(r["seq_length"])]
            pd.DataFrame(0., index=ids, columns=TARGETS).to_csv(root / "sample_submission.csv", index_label="id_seqpos")

            common = ["run.py", "--data-dir", str(root), "--output-dir", str(out),
                      "--ernie-dir", str(root / "cache"), "--weight-file", str(weight),
                      "--device", "cpu", "--epochs", "1", "--freeze-epochs", "0",
                      "--batch-size", "4", "--accum", "2", "--clusters", "2",
                      "--trees", "2", "--jobs", "1", "--heads", "model.linear", "model.cnn", "model.gnn",
                      "--head-options", json.dumps({"model.cnn": {"hidden": 8}, "model.gnn": {"hidden": 8}})]

            def run(argv):
                with patch.object(sys, "argv", argv), patch("model.pretrain.RibonanzaNet", TinyEncoder), \
                        patch("train.load_pretrained", return_value=None):
                    run.main()

            run(common + ["--stage", "train"])
            run(common + ["--stage", "fit", "--ensemble", "model.ensemble.ridge",
                          "--ensemble-models", "model.linear", "model.cnn"])
            stack = json.loads((out / "stack/config.json").read_text())
            self.assertEqual(list(stack["models"]), ["model.linear", "model.cnn"])
            self.assertEqual(stack["names"], ["linear", "cnn"])
            self.assertEqual(stack["method"], "ridge")
            self.assertEqual(len(pd.read_csv(out / "stack/scores.csv")), 6)
            for head in ("linear", "cnn", "gnn"):
                dirs = {head: out / head}
                read_oof(dirs, pd.read_csv(out / "stack/splits.csv"), range(5))

            run(common + ["--stage", "predict"])
            submission = out / "submission.csv"
            contents = submission.read_bytes()
            self.assertTrue((out / "stack/models.joblib").is_file())
            self.assertEqual(list(pd.read_csv(submission, index_col=0).index), ids)
            submission.unlink()
            run(common + ["--stage", "predict"])
            self.assertEqual(submission.read_bytes(), contents)

            held = root / "independent"
            all_args = list(common)
            all_args[all_args.index("--output-dir") + 1] = str(held)
            run(all_args + ["--stage", "all", "--holdout", "0"])
            self.assertTrue((held / "holdout/scores.csv").is_file())

    def test_head_options_for_file(self):
        path = Path(__file__).parent / "model" / "mlp.py"
        self.assertEqual(resolve_head(str(path)), str(path.resolve()))
        # Constructor interface used by Regressor.
        model = load_head(str(path))(in_dim=16, hidden=8)
        self.assertEqual(model(torch.zeros(1, 3, 16)).shape, (1, 3, 5))


if __name__ == "__main__":
    unittest.main()
