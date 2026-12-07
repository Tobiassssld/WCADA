import sys
from pathlib import Path
import unittest
import importlib.util
import math
import random
import tempfile

import networkx as nx
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'scripts')]
from cada import cada, infomap_community
from data_gen import random_anomaly, replace_anomaly, heavy_anomaly
from metrics import minmax, ensemble, top_k, f1_score, jaccard_sim
from oddball import oddball, fit_powerlaw_robust
from preprocess_enron import build_graph


class CoreTests(unittest.TestCase):
    def test_cada(self):
        G = nx.Graph(); G.add_weighted_edges_from([('a','b',3),('a','c',1)]); G.add_node('d')
        partition = lambda _: [{'a','b'}, {'c','d'}]
        self.assertEqual(cada(G, partition)['a'], 2)
        self.assertAlmostEqual(cada(G, partition, True)['a'], 4/3)
        self.assertEqual(cada(G, partition)['d'], -1)

    def test_invalid_partition(self):
        with self.assertRaises(ValueError):
            cada(nx.path_graph(3), lambda _: [{0,1}])

    def test_metrics(self):
        self.assertEqual(ensemble({0:10,1:20},{0:100,1:0},.75),{0:.25,1:.75})
        self.assertEqual(minmax({0:4,1:4}),{0:0,1:0})
        self.assertEqual(top_k({1:2,2:4},0),[])
        self.assertAlmostEqual(f1_score([1,2],[2,3]),.5)
        self.assertAlmostEqual(jaccard_sim([1,2],[2,3]),1/3)

    def test_oddball(self):
        G = nx.karate_club_graph()
        scores, details = oddball(G)
        self.assertEqual(set(scores),set(G))
        self.assertTrue(all(math.isfinite(x) and x >= 0 for x in scores.values()))
        self.assertEqual(fit_powerlaw_robust([2,2],[3,3])[1],0)

    def test_anomalies(self):
        random.seed(42); np.random.seed(42)
        G = nx.cycle_graph(100); nx.set_edge_attributes(G,1.,'weight')
        H,t = random_anomaly(G.copy(),2,3,10,3,1.5,5)
        self.assertEqual(len(H),102); self.assertTrue(set(t)<=set(H))
        H,t = replace_anomaly(G.copy(),2,90,3,100)
        self.assertEqual(len(H),90); self.assertTrue(set(t)<=set(H))
        H,t = heavy_anomaly(G.copy(),2)
        self.assertEqual(len(H),100); self.assertEqual(len(t),2)

    def test_enron_headers(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'1.'
            path.write_text('From: A@example.org\nTo: B@example.org,\n C@example.org\nCc: b@example.org\n\nBody\n')
            G = build_graph(Path(d))
            self.assertEqual(G.number_of_edges(),2)
            self.assertEqual(G['a@example.org']['b@example.org']['weight'],1)

    @unittest.skipUnless(importlib.util.find_spec('infomap'), 'Infomap unavailable')
    def test_infomap_labels(self):
        G = nx.Graph(); G.add_edge('a','2',weight=1); G.add_node('isolated')
        partition = infomap_community(G, num_trials=2)
        self.assertEqual(set().union(*partition),set(G))
        self.assertEqual(sum(map(len,partition)),len(G))

if __name__ == '__main__':
    unittest.main()
