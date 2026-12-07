"""Run revised synthetic or Enron experiments without overwriting archived results."""
from argparse import ArgumentParser
from functools import partial
from itertools import combinations
from pathlib import Path
import json
import random
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from cada import cada, infomap_community
from data_gen import base_graph_gen, random_anomaly, replace_anomaly, heavy_anomaly
from oddball import oddball
from metrics import ensemble, f1_score, jaccard_sim, top_k

FAMILIES = ('random', 'replace', 'weight')
MIXING = (.1, .2, .3, .4, .5)
COEFS = (0, .2, .4, .6, .8, 1)


def make_graph(family, n, anomalies, muw):
    size = {'random': n-anomalies, 'replace': n+10*anomalies, 'weight': n}[family]
    k = 2*size**.15
    kmax = int(size**.5)
    strength = 1.8*k
    for _ in range(10):
        try:
            G = base_graph_gen(size, k, kmax, 1.5, .3, 3, 2, muw, strength)
        except nx.ExceededMaxIterations:
            continue
        break
    else:
        raise RuntimeError('LFR generation failed after 10 attempts; try another seed or size')
    if family == 'random':
        G, truth = random_anomaly(G, anomalies, k, kmax, 3, 1.5, strength)
    elif family == 'replace':
        G, truth = replace_anomaly(G, anomalies, n, k, size)
    else:
        G, truth = heavy_anomaly(G, anomalies)
    if len(G) != n or len(truth) != anomalies:
        raise RuntimeError('Unexpected graph or anomaly count')
    return G, truth


def detectors(G, seed, trials, louvain_only=False):
    louvain = nx.community.louvain_communities(G, seed=seed, weight='weight') if G.number_of_edges() else [{v} for v in G]
    scores = {'OddBall': oddball(G)[0], 'CADA-L': cada(G, lambda _: louvain), 'WCADA-L': cada(G, lambda _: louvain, True)}
    if not louvain_only:
        partition = infomap_community(G, seed, trials)
        scores.update({'CADA-I': cada(G, lambda _: partition), 'WCADA-I': cada(G, lambda _: partition, True)})
    return scores


def synthetic(args):
    settings = MIXING if args.experiment == 1 else COEFS
    methods = ['OddBall', 'CADA-L', 'CADA-I', 'WCADA-L', 'WCADA-I'] if not args.louvain_only else ['OddBall','CADA-L','WCADA-L']
    if args.experiment == 2:
        methods = ['Ensemble']
    results = np.zeros((args.repeats, len(settings), 3, len(methods)))
    for r in range(args.repeats):
        for f, family in enumerate(FAMILIES):
            cached = None
            for j, setting in enumerate(settings):
                # For coefficient sweeps, hold the graph and component scores fixed.
                if args.experiment == 1 or cached is None:
                    G, truth = make_graph(family, args.nodes, args.nodes//100, setting if args.experiment == 1 else .2)
                    scores = detectors(G, random.randrange(1, 2**31), args.infomap_trials, args.louvain_only)
                    cached = G, truth, scores
                else:
                    G, truth, scores = cached
                if args.experiment == 2:
                    scores = {'Ensemble': ensemble(scores['WCADA-L' if args.louvain_only else 'WCADA-I'], scores['OddBall'], setting)}
                for m, method in enumerate(methods):
                    results[r,j,f,m] = f1_score(top_k(scores[method], len(G)//100), truth)
                print(f'repetition {r+1}, {family}, setting {setting}: complete', flush=True)
    np.save(args.output / 'scores.npy', results)
    for f, family in enumerate(FAMILIES):
        fig, ax = plt.subplots()
        for m, method in enumerate(methods):
            values = results[:,:,f,m]
            mean, std = values.mean(axis=0), values.std(axis=0)
            ax.plot(settings, mean, marker='o', label=method)
            ax.fill_between(settings, mean-std, mean+std, alpha=.15)
        ax.set(xlabel='Weight mixing' if args.experiment == 1 else 'WCADA coefficient', ylabel='F1', title=f'{family.title()} anomalies')
        ax.legend(); fig.tight_layout(); fig.savefig(args.output / f'{family}.png'); plt.close(fig)
    return {'axes': ['repetition','setting','anomaly_family','method'], 'settings': settings, 'families': FAMILIES, 'methods': methods}


def enron(args):
    G = nx.read_weighted_edgelist(args.enron)
    scores = detectors(G, args.seed, args.infomap_trials, args.louvain_only)
    scores['Ensemble'] = ensemble(scores['WCADA-L' if args.louvain_only else 'WCADA-I'], scores['OddBall'], .6)
    ranked = {name: top_k(s, len(G)) for name,s in scores.items()}
    actors = ('kenneth.lay@enron.com','andrew.fastow@enron.com','jeff.skilling@enron.com')
    ranks = {name: {a.split('@')[0]: order.index(a)+1 if a in order else None for a in actors} for name,order in ranked.items()}
    k = len(G)//100
    overlaps = {f'{a} / {b}': jaccard_sim(ranked[a][:k],ranked[b][:k]) for a,b in combinations(ranked,2)}
    return {'nodes': len(G), 'edges': G.number_of_edges(), 'top_k': k, 'actor_ranks': ranks, 'top_k_jaccard': overlaps}


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('--experiment', type=int, choices=(1,2,3), required=True)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--nodes', type=int, default=10000)
    p.add_argument('--repeats', type=int, default=10)
    p.add_argument('--infomap-trials', type=int, default=50)
    p.add_argument('--louvain-only', action='store_true', help='Reduced experiment, not the paper configuration')
    p.add_argument('--enron', type=Path, default=ROOT/'data/enron_edgelist.tsv')
    p.add_argument('--output', type=Path, required=True, help='New directory for revised outputs')
    args = p.parse_args()
    if args.nodes < 200 or args.repeats < 1 or args.infomap_trials < 1:
        p.error('Use at least 200 nodes and positive repetitions/trials')
    if args.output.resolve().is_relative_to((ROOT/'results').resolve()) or args.output.exists():
        p.error('Use a new output directory outside archived results/')
    args.output.mkdir(parents=True)
    random.seed(args.seed); np.random.seed(args.seed)
    config = {k: str(v) if isinstance(v, Path) else v for k,v in vars(args).items()}
    (args.output/'config.json').write_text(json.dumps(config, indent=2))
    summary = enron(args) if args.experiment == 3 else synthetic(args)
    (args.output/'summary.json').write_text(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
