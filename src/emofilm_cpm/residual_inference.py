"""Inference for the existing strict within-run partial correlations only."""

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .artifacts import checked_path, digest, new_output, verify, verify_tree


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def project(x, y, cutoff):
    scale = x.std(axis=0)
    scale[scale == 0] = 1
    design = np.column_stack((np.ones(len(x)), (x - x.mean(axis=0)) / scale))
    u, s, _ = np.linalg.svd(design, full_matrices=False)
    q = u[:, s > s[0] * cutoff]
    residual = y - q @ (q.T @ y)
    return q, residual


def pearson_columns(y, p):
    y, p = y - y.mean(axis=0), p - p.mean(axis=0)
    den = np.linalg.norm(y, axis=0) * np.linalg.norm(p, axis=0)
    assert np.all(den > 1e-12)
    return (y * p).sum(axis=0) / den


def shifted_partial_curves(q, ey, ep):
    """All integer shifts, with nuisance reprojection in the denominator."""
    n = len(ey)
    fy, fp = np.fft.rfft(ey, axis=0), np.fft.rfft(ep, axis=0)
    numerators = np.fft.irfft(fy * np.conj(fp), n=n, axis=0)
    removed_energy = np.zeros_like(numerators)
    fq = np.fft.rfft(q, axis=0)
    for j in range(q.shape[1]):
        q_dot_shift = np.fft.irfft(fq[:, j, None] * np.conj(fp), n=n, axis=0)
        removed_energy += q_dot_shift**2
    energy = (ep**2).sum(axis=0)
    remaining = energy[None, :] - removed_energy
    assert np.isfinite(remaining).all() and np.all(remaining > 1e-12)
    curves = numerators / np.sqrt((ey**2).sum(axis=0)[None, :] * remaining)
    assert np.isfinite(curves).all() and np.max(np.abs(curves)) <= 1 + 1e-10
    return curves, float(np.min(remaining / energy[None, :]))


def holm(values):
    values = np.asarray(values)
    order = np.argsort(values)
    ordered = np.maximum.accumulate(values[order] * np.arange(len(values), 0, -1))
    result = np.empty_like(values)
    result[order] = np.minimum(ordered, 1)
    return result


def aggregate_items(items):
    runs = items.groupby(
        ["subject", "seed", "film", "run_id", "definition"], as_index=False
    ).partial_r.mean()
    spf = runs.groupby(["subject", "seed", "film", "definition"], as_index=False).partial_r.mean()
    pf = spf.groupby(["subject", "film", "definition"], as_index=False).partial_r.mean()
    films = pf.groupby(["film", "definition"], as_index=False).partial_r.mean()
    seed_films = spf.groupby(["seed", "film", "definition"], as_index=False).partial_r.mean()
    seeds = seed_films.groupby(["seed", "definition"], as_index=False).partial_r.mean()
    return films, seeds, pf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pilot-subjects", type=int, default=0)
    args = parser.parse_args()
    if sys.flags.optimize:
        raise ValueError('Run without -O; numerical invariants require enabled assertions')
    if not 0 <= args.pilot_subjects <= 30:
        raise ValueError("Invalid participant limit")
    source = args.source.resolve()
    artifacts = verify_tree(source, group='residual')
    manifest_hash = digest(source / 'artifacts.json')
    if digest(source / 'protocol.json') != '0e0b37f5e2b2035c2cb068c522f8a8b60b9345eacdae131d20472a8267a08d47':
        raise ValueError('Not the frozen strict-residual protocol')
    cfg = json.loads((source / "protocol.json").read_text())
    source_cfg = json.loads((source / "definitions.json").read_text())
    out = new_output(args.output, source)
    started = time.monotonic()
    runs = pd.read_csv(source / "runs.csv")
    inventory = pd.read_csv(source / "inputs.csv")
    required = {'protocol.json', 'definitions.json', 'runs.csv', 'inputs.csv',
                'reference/per_item.csv', 'reference/summary.csv'} | set(inventory.path)
    if required != {r['path'] for r in artifacts['files']}:
        raise ValueError('Artifact manifest does not match the consumed residual inputs')
    if (source_cfg['seeds'] != [0, 1, 2, 3, 4, 5, 42, 123, 456, 789]
            or source_cfg['definitions'] != {'Feeling4': [25, 26, 29, 30], 'Feeling7': list(range(25, 32))}
            or source_cfg['nonfeeling_indices'] != list(range(25)) + list(range(32, 37))
            or source_cfg['prediction_fields'] != {'Feeling4': 'reference4', 'Feeling7': 'reference7'}):
        raise ValueError('Residual targets, predictors or seeds changed')
    if (len(runs), runs.subject.nunique(), runs.film.nunique()) != (399, 30, 14):
        raise ValueError("Expected corrected 399 runs")
    if inventory.duplicated(["subject", "seed"]).any() or len(inventory) != 300:
        raise ValueError("Expected 300 distinct subject-seed inputs")
    subjects = sorted(inventory.subject.unique())
    if args.pilot_subjects:
        subjects = subjects[:args.pilot_subjects]
    films = sorted(runs.film.unique())
    definitions = list(source_cfg["definitions"])
    seeds = source_cfg["seeds"]
    assert len(films) == 14 and len(seeds) == 10 and len(definitions) == 2
    n_rep = cfg["temporal_surrogate"]["replicates"]
    rng = np.random.default_rng(cfg["temporal_surrogate"]["random_seed"])
    fractions = rng.random((len(films), n_rep))
    fraction_by_film = dict(zip(films, fractions))
    expected = pd.read_csv(source / "reference/per_item.csv")
    key_names = ["subject", "seed", "film", "run_id", "definition", "feature_index"]
    lookup = expected.set_index(key_names).partial_r.to_dict()
    metadata, item_rows, diagnostics = [], [], []
    surrogate_run_arrays, run_curves = [], {}
    input_rows = []
    max_item_error = max_direct_error = max_orthogonality = 0.0
    for subject in subjects:
        entries = inventory[inventory.subject == subject]
        assert sorted(entries.seed.tolist()) == sorted(seeds)
        blocks, layout, truth_lookup = [], [], []
        keys = targets = None
        offset = 0
        for seed in seeds:
            entry = entries[entries.seed == seed].iloc[0]
            path = checked_path(source, entry.path)
            assert sha(path) == entry.sha256
            input_rows.append(entry.to_dict())
            with np.load(path, allow_pickle=False) as z:
                if keys is None:
                    keys, targets = z["keys"].copy(), z["targets"].astype(float)
                    assert len(np.unique(keys, axis=0)) == len(keys)
                else:
                    np.testing.assert_array_equal(keys, z["keys"])
                    np.testing.assert_array_equal(targets, z["targets"])
                for definition in definitions:
                    indices = source_cfg["definitions"][definition]
                    p = z[source_cfg["prediction_fields"][definition]].astype(float)
                    assert p.shape == (len(keys), len(indices)) and np.isfinite(p).all()
                    blocks.append(p)
                    truth_lookup.extend(i - 25 for i in indices)
                    layout.append((seed, definition, offset, offset + len(indices)))
                    offset += len(indices)
        all_pred = np.concatenate(blocks, axis=1)
        assert all_pred.shape[1] == 110
        for ri in np.unique(keys[:, 0]):
            mask = keys[:, 0] == ri
            run = runs.iloc[int(ri)]
            assert run.subject == subject
            assert np.all(np.diff(keys[mask, 1]) == 1)
            x = targets[mask][:, source_cfg["nonfeeling_indices"]]
            combined = np.column_stack((targets[mask, 25:32], all_pred[mask]))
            q, residual = project(x, combined, cfg["svd_relative_cutoff"])
            assert q.shape[1] == 31
            ey, ep = residual[:, :7][:, truth_lookup], residual[:, 7:]
            orth = float(np.max(np.abs(q.T @ residual) / np.linalg.norm(residual, axis=0)[None, :]))
            assert orth < 1e-10
            max_orthogonality = max(max_orthogonality, orth)
            curves, min_energy_ratio = shifted_partial_curves(q, ey, ep)
            n = int(mask.sum())
            m = int(np.ceil(cfg["temporal_surrogate"]["minimum_shift_seconds"] / run.tr))
            assert n > 2 * m
            direct_errors = []
            for shift in sorted({0, m, n - m, n // 2, n - 1}):
                shifted = np.roll(ep, shift, axis=0)
                shifted -= q @ (q.T @ shifted)
                direct = pearson_columns(ey, shifted)
                error = float(np.max(np.abs(direct - curves[shift])))
                assert error < cfg["validation"]["absolute_tolerance"]
                direct_errors.append(error)
                shifted_orth = float(np.max(np.abs(q.T @ shifted) / np.linalg.norm(shifted, axis=0)[None, :]))
                assert shifted_orth < 1e-10
            max_direct_error = max(max_direct_error, max(direct_errors))
            curve_blocks = {definition: [] for definition in definitions}
            for seed, definition, a, b in layout:
                curve_blocks[definition].append(curves[:, a:b].mean(axis=1))
                for j, feature in enumerate(source_cfg["definitions"][definition]):
                    value = float(curves[0, a + j])
                    key = (subject, seed, run.film, run.run_id, definition, feature)
                    error = abs(value - lookup[key])
                    assert error < cfg["validation"]["absolute_tolerance"]
                    max_item_error = max(max_item_error, error)
                    item_rows.append(dict(zip(key_names, key), partial_r=value))
            mean_curve = np.column_stack([np.mean(curve_blocks[d], axis=0) for d in definitions])
            shifts = m + np.floor(fraction_by_film[run.film] * (n - 2 * m + 1)).astype(int)
            assert np.all(shifts >= m) and np.all(n - shifts >= m)
            surrogate_run_arrays.append(mean_curve[shifts])
            curve_key = f"run_{len(metadata):04d}"
            run_curves[curve_key] = mean_curve
            metadata.append(dict(subject=subject, film=run.film, run_id=run.run_id,
                                 n_points=n, tr=float(run.tr), min_shift=m, curve_key=curve_key))
            diagnostics.append(dict(run_id=run.run_id, rank=q.shape[1], residual_Q_max=orth,
                max_direct_shift_error=max(direct_errors), min_reprojected_energy_ratio=min_energy_ratio))
        print(json.dumps(dict(event="subject_complete", subject=subject, subjects_done=subjects.index(subject)+1,
                              n_subjects=len(subjects), runs_done=len(metadata), seconds=time.monotonic()-started)), flush=True)
    items = pd.DataFrame(item_rows)
    meta = pd.DataFrame(metadata)
    film_scores, seed_scores, participant_film = aggregate_items(items)
    per_film_null = np.empty((len(films), n_rep, len(definitions)))
    raw_null = np.stack(surrogate_run_arrays)
    for j, film in enumerate(films):
        film_rows = meta[meta.film == film]
        by_subject = [raw_null[g.index.to_numpy()].mean(axis=0) for _, g in film_rows.groupby("subject")]
        assert by_subject
        per_film_null[j] = np.mean(by_subject, axis=0)
    null_means = per_film_null.mean(axis=0)
    pivot = film_scores.pivot(index="film", columns="definition", values="partial_r").loc[films, definitions]
    bootstrap = cfg["bootstrap"]
    draws = np.random.default_rng(bootstrap["random_seed"]).integers(0, len(films), (bootstrap["replicates"], len(films)))
    boot_means = pivot.to_numpy()[draws].mean(axis=1)
    ci = np.quantile(boot_means, [.025, .975], axis=0)
    rows = []
    for d, definition in enumerate(definitions):
        observed = float(pivot[definition].mean())
        exceed = int(np.count_nonzero(null_means[:, d] >= observed))
        rows.append(dict(definition=definition, partial_r=observed, ci_low=ci[0, d], ci_high=ci[1, d],
            positive_films=int((pivot[definition] > 0).sum()), n_films=len(films), n_subjects=len(subjects),
            n_seeds=len(seeds), n_runs=len(meta), surrogate_replicates=n_rep, surrogate_exceedances=exceed,
            temporal_p=(1+exceed)/(1+n_rep), null_mean=float(null_means[:, d].mean()),
            null_q025=float(np.quantile(null_means[:, d], .025)), null_q975=float(np.quantile(null_means[:, d], .975)),
            null_max=float(null_means[:, d].max())))
    summary = pd.DataFrame(rows)
    summary["temporal_p_holm"] = holm(summary.temporal_p)
    if not args.pilot_subjects:
        assert len(items) == cfg["validation"]["reproduce_all_existing_item_scores"]
        assert len(meta) == 399 and len(subjects) == 30 and len(input_rows) == 300
        assert sum(r["n_points"] for r in metadata) == 207250
        old_summary = pd.read_csv(source / "reference/summary.csv").set_index("definition")
        for row in rows:
            assert abs(row["partial_r"] - old_summary.loc[row["definition"], "partial_r"]) < 1e-10
    for name, data in [("per_item", items), ("per_film", film_scores), ("per_seed", seed_scores),
                       ("participant_film", participant_film), ("run_metadata", meta),
                       ("diagnostics", pd.DataFrame(diagnostics)), ("summary", summary),
                       ("input_inventory", pd.DataFrame(input_rows))]:
        data.to_csv(out / f"{name}.csv", index=False)
    np.savez_compressed(out / "surrogates.npz", films=np.array(films), definitions=np.array(definitions),
                        fractions=fractions, film_surrogates=per_film_null, mean_surrogates=null_means)
    np.savez_compressed(out / "run_curves.npz", **run_curves)
    np.savez_compressed(out / "bootstrap.npz", film_indices=draws, bootstrap_means=boot_means)
    if digest(source / 'artifacts.json') != manifest_hash:
        raise ValueError('Artifact manifest changed during analysis')
    verify(source, artifacts['files'])
    completion = dict(status="COMPLETE", pilot=bool(args.pilot_subjects), seconds=time.monotonic()-started,
        protocol_sha256=sha(source / "protocol.json"), code_sha256=sha(Path(__file__)), python=platform.python_version(),
        numpy=np.__version__, pandas=pd.__version__, input_files=len(input_rows), runs=len(meta), item_rows=len(items),
        max_existing_item_difference=max_item_error, max_explicit_shift_difference=max_direct_error,
        max_residual_Q_projection=max_orthogonality, input_files_unchanged=True,
        scope="Within-run partial-correlation inference conditional on observed cohort/frozen models; approximate synchronized temporal surrogates",
        neural_training=False, neural_inference=False, manuscript_modified=False,
        output_sha256={p.name: sha(p) for p in out.iterdir() if p.is_file()})
    write_json(out / "complete.json", completion)
    print(summary.to_string(index=False), flush=True)
    print(json.dumps(completion), flush=True)


if __name__ == "__main__":
    main()
