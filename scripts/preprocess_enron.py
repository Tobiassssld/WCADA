"""Build a local undirected weighted email graph from the Enron corpus."""
from argparse import ArgumentParser
from collections import Counter
from email import policy
from email.parser import BytesHeaderParser
from email.utils import getaddresses
from pathlib import Path
import networkx as nx


def build_graph(maildir: Path) -> nx.Graph:
    edges = Counter()
    for path in sorted(maildir.rglob('*')):
        if not path.is_file() or not path.name.endswith('.'):
            continue
        try:
            with path.open('rb') as stream:
                msg = BytesHeaderParser(policy=policy.compat32).parse(stream)
        except OSError as exc:
            raise OSError(f'Cannot read {path}') from exc
        senders = getaddresses(msg.get_all('From', []))
        if not senders:
            continue
        sender = senders[0][1].lower()
        recipients = getaddresses([v for h in ('To','Cc','Bcc') for v in msg.get_all(h, [])])
        for recipient in {address.lower() for _, address in recipients}:
            if '@' in sender and '@' in recipient and sender != recipient:
                edges[tuple(sorted((sender, recipient)))] += 1
    graph = nx.Graph()
    graph.add_weighted_edges_from((u,v,w) for (u,v),w in edges.items())
    return graph


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--maildir', type=Path, required=True)
    p.add_argument('--output', type=Path, default=Path('data/enron_edgelist.tsv'))
    args = p.parse_args()
    if not args.maildir.is_dir():
        p.error('maildir must be an existing directory')
    graph = build_graph(args.maildir)
    if not graph:
        p.error('No email edges found; check the corpus layout')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    nx.write_weighted_edgelist(graph, args.output, delimiter='\t')
    print(f'{graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges')
