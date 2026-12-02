"""Scientific definitions from src/analysis420/vendor/public/replay_ablation.py; see provenance/submission420.json."""


def test_mean(nf):
    means=nf.mean(dim=(0,1),keepdim=True)
    return means

def mean_block(nf, means, start, a, b):
    block=nf[start:start+128].clone()
    block[...,a:b]=means[...,a:b]
    return block
