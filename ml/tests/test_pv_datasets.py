"""Tests for the SolarFCD and PV-mismatch loaders, using small synthetic folders (no real data needed)."""
import sys, tempfile, unittest
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml"))

from solarguard_mtl import pv_datasets as P  # noqa: E402
from solarguard_mtl.data import DatasetLayoutError  # noqa: E402


def touch(path: Path, text: str = "x"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


class FcdTests(unittest.TestCase):
    def test_split_and_class_folders(self):
        root = Path(tempfile.mkdtemp())
        for split in ("Train", "Test"):
            for c in P.FCD_CLASSES:
                for k in range(2):
                    touch(root / split / c / f"{k}.jpg")
        touch(root / "Test" / "Healthy" / "notes.txt")           # non-images are ignored
        recs = P.load_solarfcd_records(root)
        self.assertEqual(len(recs), 16)
        self.assertEqual({r["split"] for r in recs}, {"train", "test"})
        self.assertEqual(P.FCD_CLASSES[[r for r in recs if r["label"] == "Structural_Fault"][0]["cls"]], "Structural_Fault")

    def test_class_folders_without_split_and_errors(self):
        root = Path(tempfile.mkdtemp())
        touch(root / "healthy" / "a.png")                         # case-insensitive class names
        recs = P.load_solarfcd_records(root)
        self.assertEqual((recs[0]["split"], recs[0]["label"]), ("all", "Healthy"))
        with self.assertRaises(DatasetLayoutError): P.load_solarfcd_records(Path(tempfile.mkdtemp()))
        empty = Path(tempfile.mkdtemp()); (empty / "Healthy").mkdir()
        with self.assertRaises(DatasetLayoutError): P.load_solarfcd_records(empty)
        with self.assertRaises(DatasetLayoutError): P.load_solarfcd_records(empty / "nope")


class LeakageAndRawTests(unittest.TestCase):
    def test_valid_split_and_leakage_detection(self):
        root = Path(tempfile.mkdtemp())
        touch(root / "Train" / "Electrical_Fault" / "Electrical (1)-E.jpg")
        touch(root / "Test" / "Electrical_Fault" / "Electrical (1).jpg")      # same photo, augmented copy in Train
        touch(root / "Valid" / "Electrical_Fault" / "Electrical (2).jpg")
        recs = P.load_solarfcd_records(root)
        self.assertEqual({r["split"] for r in recs}, {"train", "test", "val"})
        self.assertEqual(P.fcd_base_name("Electrical (4)-EE.jpg"), "electrical (4)")
        leaks = P.fcd_leakage(recs)
        self.assertEqual(len(leaks), 1); self.assertEqual(leaks[0]["splits"], ["test", "train"])

    def test_raw_panel_letters_and_separate_modules(self):
        root = Path(tempfile.mkdtemp())
        for c in P.CONDITIONS:
            touch(root / "RawData" / "M5_30112" / "ElectricalData" / f"PanelA_{c}.accdb", "x")
        touch(root / "ProcessedData" / "SP090P" / "ElectricalData" / "Panel1_Clean.csv", "x")
        recs = P.load_mismatch_records(root)
        self.assertEqual(len(recs), 4)
        self.assertEqual({r["module"] for r in recs}, {"RawData/M5_30112", "ProcessedData/SP090P"})
        self.assertIn("A", {r["panel"] for r in recs})


def iv_csv(isc=8.0, voc=21.0, n=60):
    v = np.linspace(0, voc, n)
    i = isc * (1 - (v / voc) ** 12)                              # smooth knee-shaped I-V curve
    return "Voltage (V),Current (A)\n" + "\n".join(f"{a:.4f},{b:.4f}" for a, b in zip(v, i)), isc, voc


class MismatchTests(unittest.TestCase):
    def build(self):
        root = Path(tempfile.mkdtemp()) / "Experimental data" / "ProcessedData" / "SP090P"
        rng = np.random.default_rng(0)
        for panel in (1, 2):
            for cond, tmax, isc in (("Clean", 40, 8.0), ("Dirt", 44, 7.0), ("Shadow", 52, 4.0)):
                grid = rng.normal(35, 1, (6, 8)); grid[2, 3] = tmax
                touch(root / "ThermalData" / f"Panel{panel}_{cond}.csv", "\n".join(",".join(f"{x:.2f}" for x in r) for r in grid))
                touch(root / "ThermalData" / f"Panel{panel}_{cond}.pdf")
                touch(root / "ElectricalData" / f"Panel{panel}_{cond}.csv", iv_csv(isc=isc)[0])
                touch(root / "ElectricalData" / f"Panel{panel}_{cond}_IV.html")
                touch(root / "ElectricalData" / f"Panel{panel}_{'Dirty' if cond == 'Dirt' else cond}_PV.html")   # dataset spells it "Dirty" here
        return root.parents[1]

    def test_records_and_dirty_spelling(self):
        recs = P.load_mismatch_records(self.build())
        self.assertEqual(len(recs), 6)
        self.assertEqual({r["condition"] for r in recs}, set(P.CONDITIONS))
        self.assertTrue(all(r["thermal_csv"] and r["iv_html"] and r["pv_html"] and r["electrical_table"] for r in recs))
        self.assertIn("1 module folder", P.mismatch_summary(recs))
        self.assertNotIn("MISSING", P.mismatch_summary(recs))

    def test_iv_features_match_known_curve(self):
        text, isc, voc = iv_csv(8.0, 21.0, n=400)
        p = Path(tempfile.mkdtemp()) / "iv.csv"; p.write_text(text)
        f = P.read_iv_from_table(p)
        self.assertAlmostEqual(f["isc"], isc, places=2); self.assertAlmostEqual(f["voc"], voc, delta=0.2)
        self.assertTrue(0.6 < f["fill_factor"] < 1.0); self.assertFalse(f["assumed_columns"])

    def test_headerless_two_columns_flagged_as_assumed_and_negative_current(self):
        v = np.linspace(0, 20, 50); i = -5 * (1 - (v / 20) ** 8)
        p = Path(tempfile.mkdtemp()) / "x.csv"
        p.write_text("\n".join(f"{a},{b}" for a, b in zip(v, i)))
        f = P.read_iv_from_table(p)
        self.assertTrue(f["assumed_columns"]); self.assertAlmostEqual(f["isc"], 5.0, places=1)
        p3 = Path(tempfile.mkdtemp()) / "three.csv"; p3.write_text("1,2,3\n4,5,6\n")
        with self.assertRaises(DatasetLayoutError): P.read_iv_from_table(p3)   # will not guess

    def test_table_power_loss_and_temperature_rise(self):
        rows = P.mismatch_table(P.load_mismatch_records(self.build()))
        shadow = [r for r in rows if r["condition"] == "Shadow" and r["panel"] == "1"][0]
        self.assertGreater(shadow["power_loss_pct_vs_clean"], 30)
        self.assertGreater(shadow["t_max_rise_vs_clean"], 8)
        clean = [r for r in rows if r["condition"] == "Clean"][0]
        self.assertAlmostEqual(clean["power_loss_pct_vs_clean"], 0.0, places=6)

    def test_unreadable_electrical_file_is_reported_not_hidden(self):
        root = Path(tempfile.mkdtemp())
        touch(root / "ProcessedData" / "SP090P" / "ElectricalData" / "Panel1_Clean.accdb", "\x00\x01binary")
        touch(root / "ProcessedData" / "SP090P" / "ThermalData" / "Panel1_Clean.csv", "30,31\n32,33")
        row = P.mismatch_table(P.load_mismatch_records(root))[0]
        self.assertIn("electrical", row["notes"]); self.assertIn("t_mean", row)

    def test_messy_csv_and_layout_errors(self):
        p = Path(tempfile.mkdtemp()) / "t.csv"
        p.write_text("Temperature\n30;31;32\n33;34;35\n;;\nbad;row;here\n36;37;38\n")
        h, m = P.read_numeric_csv(p)
        self.assertEqual(m.shape, (3, 3)); self.assertEqual(h, ["Temperature"])
        with self.assertRaises(DatasetLayoutError): P.load_mismatch_records(Path(tempfile.mkdtemp()))
        e = Path(tempfile.mkdtemp()) / "e.csv"; e.write_text("")
        with self.assertRaises(DatasetLayoutError): P.read_numeric_csv(e)

    def test_cli_inventory_runs(self):
        import io, contextlib
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(P.main(["--mismatch", str(self.build())]), 0)
        self.assertIn("power_loss_pct_vs_clean", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
