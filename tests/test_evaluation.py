import tempfile
import unittest
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from ids.evaluation import save_predictions
from ids.preprocess import COL_NAMES, load_splits, read_partition
from simulation.benchmark import measure, run_trial
from simulation.experiments import checked_scores


def row(duration, service, label):
    values = dict.fromkeys(COL_NAMES, 0)
    values.update(duration=duration, protocol_type="tcp", service=service, flag="SF", label=label)
    return [values[col] for col in COL_NAMES]


class OfficialSplitTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        train = pd.DataFrame([row(0, "known", "normal"), row(2, "known", "other")]*6)
        test = pd.DataFrame([row(4, "test_only", "normal"), row(6, "test_only", "other")])
        train.to_csv(self.root/"KDDTrain+.txt", index=False, header=False)
        test.to_csv(self.root/"KDDTest+.txt", index=False, header=False)

    def test_fit_sees_only_training_categories_and_ranges(self):
        X, T, y, truth, scaler, encoders = load_splits(self.root)
        self.assertEqual((len(X), len(T)), (12,2))
        np.testing.assert_array_equal(T.duration, [2,3])
        self.assertNotIn("test_only", encoders["service"].categories_[0])
        self.assertTrue((T.service == -1).all())
        self.assertEqual(list(truth), [0,1])
        self.assertEqual(list(y[:2]), [0,1])

    def test_subsample_never_changes_official_test_membership(self):
        first = load_splits(self.root)
        second = load_splits(self.root, .5)
        self.assertEqual(len(second[0]), 6)
        pd.testing.assert_series_equal(first[3], second[3])
        pd.testing.assert_frame_equal(first[1], second[1])

    def test_invalid_download_is_rejected(self):
        path = self.root/"KDDTrain+.txt"
        path.write_text("404: Not Found", encoding="ascii")
        with self.assertRaisesRegex(ValueError, "43"):
            read_partition(path)

    def test_scores_follow_predictions_and_reject_reordered_truth(self):
        names = ["KNN","SVM","ANN","Ensemble"]
        out = self.root/"predictions.csv.gz"
        save_predictions(out,[0,1],dict.fromkeys(names,[1,1]))
        s = checked_scores(out,self.root/"KDDTest+.txt")
        self.assertEqual(s["Ensemble"], {"accuracy":.5,"tn":0,"fp":1,"fn":0,"tp":1})
        save_predictions(out,[1,0],dict.fromkeys(names,[1,1]))
        with self.assertRaises(ValueError):
            checked_scores(out,self.root/"KDDTest+.txt")


class RoutingTest(unittest.TestCase):
    def test_independent_routes_change_hops_and_energy(self):
        g = nx.Graph()
        g.add_weighted_edges_from([(0,1,5),(1,2,5),(0,2,7)],weight="distance")
        direct = measure(g,{0:[0,2]},[0],1)
        indirect = measure(g,{0:[0,1,2]},[0],1)
        self.assertEqual(direct["transmissions"],1)
        self.assertEqual(indirect["transmissions"],2)
        self.assertGreater(indirect["total_delay_s"],direct["total_delay_s"])
        self.assertNotEqual(indirect["energy_mj"],direct["energy_mj"])

    def test_conservation_reproducibility_and_queue_pressure(self):
        group = run_trial(30,100,42)
        self.assertEqual(group,run_trial(30,100,42))
        self.assertTrue(all(r["offered"] == r["delivered"]+r["queue_drops"]+r["unroutable"] for r in group))
        g = nx.Graph()
        g.add_edge(0,1,distance=2)
        self.assertEqual(measure(g,{0:[0,1]},[0]*100,1)["queue_drops"],0)
        self.assertGreater(measure(g,{0:[0,1]},[0]*100,1000)["queue_drops"],0)


if __name__ == "__main__":
    unittest.main()
