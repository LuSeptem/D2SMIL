import csv
import hashlib
import shutil
import subprocess
import sys
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from create_splits import generate, read_cohort
from dataset_modules.dataset_generic import read_splits
from models.model_d2smil import D2S_MIL, semantic_score
from scripts.summarize_results import aggregate, records
from mil_utils.core_utils import epoch_orders, lr_at
from mil_utils.eval_utils import metrics
from mil_utils.text_utils import ENCODER, from_bank, prompt_spec, signature

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(2)


def fixture(model):
    gen = torch.Generator().manual_seed(2026)
    with torch.no_grad():
        for _, p in sorted(model.named_parameters()):
            p.copy_(torch.randn(p.shape, generator=gen) * 0.025)
        model.branch_fusion.bias.fill_(0.5)
    return torch.randn(1, 37, 512, generator=gen)


def synthetic_model():
    generator = torch.Generator().manual_seed(123)
    banks = {f"{branch}_{role}": torch.randn(n, 512, generator=generator)
             for branch in ("tissue", "cellular")
             for role, n in (("diagnostic", 6), ("nondiagnostic", 3))}
    return D2S_MIL(classes=["IDC", "ILC"], counts=[3, 3], banks=banks)


class FullModel(unittest.TestCase):
    def test_strict_restore(self):
        model = synthetic_model().eval()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 2106893)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "weights.pt"
            state = model.state_dict()
            self.assertEqual(state["_extra_state"]["model_type"], "D2S-MIL")
            torch.save(state, path)
            restored = D2S_MIL.from_checkpoint(path).eval()
            self.assertEqual(restored.classes, ("IDC", "ILC"))
            x = torch.randn(17, 512)
            a, b = model(x), restored(x, label=0, smoothing=0.08)
            self.assertTrue(torch.equal(a["logits"], b["logits"]))
            self.assertTrue(torch.equal(b["loss_main"], -b["logits"].log_softmax(1)[0, 0]))
            torch.testing.assert_close(a["fused_attention"].sum(1), torch.ones(6))
            self.assertTrue(torch.all(a["gate"] == 0.5))
            del state["image_compression.bias"]
            torch.save(state, path)
            with self.assertRaises(RuntimeError):
                D2S_MIL.from_checkpoint(path)

    def test_study_checkpoint(self):
        model = synthetic_model().eval()
        state = model.state_dict()
        x = torch.randn(23, 512)
        expected = model(x)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "weights.pt"
            for name in ("Model D", "D2S_MIL_PromptRoleGateLinearNoLN_TextNonPosDiv"):
                with self.subTest(model_type=name):
                    state["_extra_state"]["model_type"] = name
                    torch.save({"state_dict": state}, path)
                    restored = D2S_MIL.from_checkpoint(path).eval()
                    self.assertEqual(restored.get_extra_state()["model_type"], "D2S-MIL")
                    actual = restored(x)
                    for field in ("logits", "fused_attention", "gate"):
                        self.assertTrue(torch.equal(expected[field], actual[field]))
            state["_extra_state"]["model_type"] = "unknown"
            torch.save(state, path)
            with self.assertRaises(ValueError):
                D2S_MIL.from_checkpoint(path)

    def test_synthetic_gradients(self):
        model = synthetic_model()
        x = fixture(model).requires_grad_()
        model(x, label=1, smoothing=0.08)["loss"].backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        for name, param in model.named_parameters():
            self.assertIsNotNone(param.grad, name)
            self.assertTrue(torch.isfinite(param.grad).all(), name)

    def test_edge_cases(self):
        r = torch.tensor([0., 1., 0., 1.])
        i = torch.tensor([0., 0., 1., 1.])
        torch.testing.assert_close(semantic_score(r, i), torch.tensor([0.5, 1., 0., 0.5]))
        model = synthetic_model()
        self.assertEqual(model(torch.randn(1, 512), label=0)["loss_aux"].item(), 0.0)
        for shape in [(0, 512), (2, 1, 512), (10, 256)]:
            with self.assertRaises(ValueError):
                model(torch.randn(shape))

    def test_training_protocol(self):
        self.assertEqual(lr_at(0, 16), 1e-5)
        self.assertEqual(lr_at(80, 16), 2e-4)
        self.assertEqual(lr_at(800, 16), 5e-6)
        result = metrics([0, 1, 1], [[0.5, 0.5], [0.5, 0.5], [0.1, 0.9]])
        self.assertEqual(result["auc"], 0.75)
        self.assertAlmostEqual(result["macro_f1"], 2 / 3)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "slides.csv"
            path.write_text("slide_id,label,split\ns,IDC,train\ns,IDC,test\n")
            with self.assertRaises(ValueError):
                read_splits(path, ("IDC", "ILC"))
            order = Path(temp) / "order.jsonl"
            order.write_text("\n".join(json.dumps(dict(epoch=i, slide_ids=["s"])) for i in range(50)))
            self.assertEqual(len(epoch_orders({"s": 0}, order, 1)), 50)
            with self.assertRaises(ValueError):
                epoch_orders({"other": 1}, order, 1)


class Reproduction(unittest.TestCase):
    def test_lung_example_split(self):
        splits = read_splits(ROOT / "splits/LUNG_8shots_fold_0.csv", ["LUAD", "LUSC"])
        seen = set()
        for name, slides, patients in (("train", 16, 16), ("val", 96, 93), ("test", 209, 187)):
            ids = {slide[:12] for slide in splits[name]}
            self.assertEqual(len(splits[name]), slides)
            self.assertEqual(len(ids), patients)
            self.assertTrue(seen.isdisjoint(ids))
            seen.update(ids)
        for label in (0, 1):
            self.assertEqual(list(splits["train"].values()).count(label), 8)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)

    def test_text_integrity(self):
        path = self.base / "BRCA.json"
        shutil.copy(ROOT / "text/BRCA.json", path)
        doc = json.loads(path.read_text(encoding="utf-8"))
        spec = prompt_spec(doc)
        n = sum(map(len, spec["groups"]))
        vectors = np.random.default_rng(13).standard_normal((n, 512), dtype=np.float32)
        np.save(path.with_suffix(".npy"), vectors)
        manifest = dict(encoder=ENCODER, prompt_sha256=signature(spec),
                        vectors_sha256=hashlib.sha256(vectors.tobytes()).hexdigest())
        path.with_suffix(".bank.json").write_text(json.dumps(manifest), encoding="utf-8")
        path.write_text(json.dumps(doc), encoding="utf-8")
        from_bank(path)
        doc["tissue"]["diagnostic_prompts_by_class"][0][0] += " edited"
        path.write_text(json.dumps(doc), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Prompt content"):
            from_bank(path)
        shutil.copy(ROOT / "text/BRCA.json", path)
        vectors = np.load(path.with_suffix(".npy"), allow_pickle=False)
        np.save(path.with_suffix(".npy"), vectors[::-1])
        with self.assertRaisesRegex(ValueError, "Vector checksum"):
            from_bank(path)

    def test_patient_groups(self):
        path = self.base / "patients.csv"
        labels = ("IDC", "ILC")
        patients = {f"{c}{i}": c for c in labels for i in range(20)}
        rows = [f"{p},{p}_{j},{c}" for p, c in patients.items() for j in range(2)]
        header = "patient_id,slide_id,label\n"
        for name, lines in (("original", rows), ("reverse", rows[::-1])):
            path.write_text(header + "\n".join(lines), encoding="utf-8")
            generate(read_cohort(path, labels), self.base / name)
        for fold in range(5):
            previous = None
            for k in (8, 4, 2):
                rel = f"{k}shots/fold_{fold}/slides.csv"
                file = self.base / "original" / rel
                self.assertEqual(file.read_bytes(), (self.base / "reverse" / rel).read_bytes())
                parts = {"train": set(), "val": set(), "test": set()}
                with file.open(newline="") as stream:
                    slides = list(csv.DictReader(stream))
                for row in slides:
                    parts[row["split"]].add(row["slide_id"].split("_")[0])
                self.assertEqual(len(slides), 4 * (k + 2 + 4))
                self.assertEqual(len(set.union(*parts.values())), 2 * (k + 2 + 4))
                for split, n in zip(parts, (k, 2, 4)):
                    for c in labels:
                        self.assertEqual(sum(patients[p] == c for p in parts[split]), n)
                if previous:
                    self.assertTrue(parts["train"] < previous["train"])
                    for split in ("val", "test"):
                        self.assertEqual(parts[split], previous[split])
                previous = parts
        with self.assertRaises(ValueError):
            generate(read_cohort(path, labels), self.base / "large", shots=[15])
        for invalid in ("IDC0,new,ILC", "IDC0,IDC0_0,IDC"):
            path.write_text(header + rows[0] + "\n" + invalid, encoding="utf-8")
            with self.assertRaises(ValueError):
                read_cohort(path, labels)

    def test_fold_summary(self):
        rows = [dict(dataset="demo", shots=2, fold=i, auc=i / 4, acc=0.5, macro_f1=0.5)
                for i in range(5)]
        summary, = aggregate(rows)
        self.assertEqual(summary["auc_mean"], 0.5)
        self.assertAlmostEqual(summary["auc_std"], (5 / 32) ** 0.5)
        for invalid in (rows[1:], rows + rows[:1]):
            with self.assertRaises(ValueError):
                list(aggregate(invalid))

    def test_grid_results(self):
        for fold in range(5):
            folder = self.base / "LUNG" / "8shots" / f"fold_{fold}"
            folder.mkdir(parents=True)
            result = dict(selected_epoch=12, test=dict(auc=0.75, acc=0.5, macro_f1=0.4))
            (folder / "result.json").write_text(json.dumps(result), encoding="utf-8")
        summary, = aggregate(records(self.base))
        self.assertEqual((summary["dataset"], summary["shots"]), ("LUNG", "8"))
        self.assertEqual(summary["auc_mean"], 0.75)

    def test_custom_cohort(self):
        bank = self.base / "custom.json"
        labels = ["alpha", "beta", "gamma"]
        bank.write_text(json.dumps({"class_names": labels}), encoding="utf-8")
        cohort = self.base / "cohort.csv"
        rows = [f"{c}{i},slide_{c}{i},{c}" for c in labels for i in range(12)]
        cohort.write_text("patient_id,slide_id,label\n" + "\n".join(rows), encoding="utf-8")
        options = ["--dataset", "Example-3", "--bank", str(bank)]
        subprocess.run([sys.executable, str(ROOT / "create_splits.py"), *options,
                        "--cohort", str(cohort)], cwd=self.base, check=True)
        folder = self.base / "data/splits/Example-3"
        self.assertEqual(len(list(folder.glob("*shots/fold_*/slides.csv"))), 15)
        preview = subprocess.check_output(
            [sys.executable, str(ROOT / "scripts/run_experiments.py"), *options,
             "--features", "features", "--dry-run"], cwd=self.base, text=True)
        self.assertEqual(preview.count("custom.json"), 15)
        self.assertIn("Example-3", preview)

    def test_grid_preview(self):
        preview = subprocess.check_output(
            [sys.executable, str(ROOT / "scripts/run_experiments.py"), "--dataset", "BRCA",
             "--features", "example features", "--output", "grid", "--dry-run"],
            cwd=self.base, text=True)
        self.assertEqual(len(preview.splitlines()), 15)
        self.assertFalse((self.base / "grid").exists())
