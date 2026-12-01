"""Evaluation utilities for the receptor-target ablation study."""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd

SUPPORTED_LIGANDS = ("PTN", "FAM3C", "EFNA5")
VEGF_LIGANDS = ("VEGFA", "VEGFB", "VEGFC", "VEGFD")
VEGF_RECEPTORS = ("FLT1", "KDR", "FLT4", "NRP1", "NRP2", "ITGA9")
VARIANTS = ("full", "fixed_database")


@dataclass(frozen=True)
class ReceptorTargetStability:
    pairwise: pd.DataFrame
    consensus_edges: pd.DataFrame


@dataclass(frozen=True)
class AblationEvaluation:
    ligand_rankings: pd.DataFrame
    seed_summary: pd.DataFrame
    component_effects: pd.DataFrame
    rank_concordance: pd.DataFrame
    receptor_target_stability: pd.DataFrame
    consensus_receptor_target_edges: pd.DataFrame


def rank_ligand_scores(
    ligands: Sequence[str],
    scores: Sequence[float] | np.ndarray,
    *,
    variant: str,
    seed: int | None,
    aggregation: str,
) -> pd.DataFrame:
    names = [str(value) for value in ligands]
    values = np.asarray(scores, dtype=float)
    order = sorted(range(len(names)), key=lambda index: (-values[index], names[index]))
    ranks = np.empty(len(names), dtype=int)
    ranks[order] = np.arange(1, len(names) + 1)
    denominator = max(len(names) - 1, 1)
    return pd.DataFrame(
        {
            "variant": str(variant),
            "seed": pd.array([seed] * len(names), dtype="Int64"),
            "aggregation": str(aggregation),
            "ligand": names,
            "score": values,
            "rank": ranks,
            "percentile": 1.0 - (ranks - 1) / denominator,
        }
    ).sort_values("rank", kind="stable", ignore_index=True)


def mass_action_ranking_table(
    ligands: Sequence[str],
    receptors: Sequence[str],
    mean_ligand: np.ndarray,
    ligand_receptor_matrix: np.ndarray,
    receptor_mean: Sequence[float] | np.ndarray,
) -> pd.DataFrame:
    mean_ligand = np.asarray(mean_ligand, dtype=float)
    active = np.asarray(ligand_receptor_matrix) != 0
    receptor_mean = np.asarray(receptor_mean, dtype=float)
    edge_scores = np.sqrt(mean_ligand[1, :, None] * receptor_mean[None, :]) * active
    edge_count = active.sum(axis=1)
    summed = edge_scores.sum(axis=1)
    mean = np.divide(summed, edge_count, out=np.zeros_like(summed), where=edge_count > 0)
    maximum = edge_scores.max(axis=1, initial=0.0)
    frames = [
        rank_ligand_scores(
            ligands, values, variant="lr_only", seed=None, aggregation=agg
        )
        for agg, values in (("sum", summed), ("mean", mean), ("max", maximum))
    ]
    return pd.concat(frames, ignore_index=True)


def summarize_ligand_rankings(
    rankings: pd.DataFrame,
    *,
    supported_ligands: Sequence[str] = SUPPORTED_LIGANDS,
    vegf_ligands: Sequence[str] = VEGF_LIGANDS,
) -> pd.DataFrame:
    supported = {str(value).casefold() for value in supported_ligands}
    vegf = {str(value).casefold() for value in vegf_ligands}
    frame = rankings.copy()
    frame["canonical_ligand"] = frame["ligand"].astype(str).str.casefold()
    rows = []
    for keys, group in frame.groupby(
        ["variant", "seed", "aggregation"], dropna=False, sort=False
    ):
        supported_frame = group[group["canonical_ligand"].isin(supported)]
        vegf_frame = group[group["canonical_ligand"].isin(vegf)]
        supported_median = float(supported_frame["percentile"].median())
        vegf_maximum = float(vegf_frame["percentile"].max())
        rows.append(
            {
                "variant": keys[0],
                "seed": keys[1],
                "aggregation": keys[2],
                "supported_median_percentile": supported_median,
                "vegf_maximum_percentile": vegf_maximum,
                "separation_margin": supported_median - vegf_maximum,
                "supported_top25": int((supported_frame["rank"] <= 25).sum()),
                "vegf_top25": int((vegf_frame["rank"] <= 25).sum()),
                "lost_distinction": supported_median - vegf_maximum <= 0.0,
            }
        )
    return pd.DataFrame(rows)


def component_effects(summary: pd.DataFrame) -> pd.DataFrame:
    primary = summary[
        (
            summary["variant"].isin(["full", "fixed_database"])
            & (summary["aggregation"] == "delta_h")
        )
        | ((summary["variant"] == "lr_only") & (summary["aggregation"] == "sum"))
    ]
    learned = primary[primary["variant"] == "full"].set_index("seed")
    fixed = primary[primary["variant"] == "fixed_database"].set_index("seed")
    lr_margin = float(
        primary.loc[primary["variant"] == "lr_only", "separation_margin"].iloc[0]
    )
    rows = []
    for seed in sorted(learned.index.astype(int)):
        full_margin = float(learned.loc[seed, "separation_margin"])
        fixed_margin = float(fixed.loc[seed, "separation_margin"])
        rows.extend(
            [
                {
                    "component": "learned_receptor_target",
                    "seed": seed,
                    "effect": full_margin - fixed_margin,
                },
                {
                    "component": "target_expression",
                    "seed": seed,
                    "effect": fixed_margin - lr_margin,
                },
            ]
        )
    result = pd.DataFrame(rows)
    result["material_threshold"] = 0.05
    return result


def receptor_target_stability(
    receptors: Sequence[str],
    targets: Sequence[str],
    weights_by_seed: Mapping[int, np.ndarray],
    *,
    top_k: int = 20,
) -> ReceptorTargetStability:
    receptor_names = [str(value) for value in receptors]
    target_names = [str(value) for value in targets]
    vegf_set = {value.casefold() for value in VEGF_RECEPTORS}
    arrays = {
        int(seed): np.asarray(value, dtype=float)
        for seed, value in weights_by_seed.items()
    }

    top: dict[int, list[set[int]]] = {}
    for seed, weights in arrays.items():
        top[seed] = [
            set(
                sorted(
                    range(len(target_names)),
                    key=lambda index: (-weights[r_idx, index], target_names[index]),
                )[:top_k]
            )
            for r_idx in range(len(receptor_names))
        ]

    pairwise_rows = []
    for left_seed, right_seed in itertools.combinations(sorted(top), 2):
        for r_idx, receptor in enumerate(receptor_names):
            left = top[left_seed][r_idx]
            right = top[right_seed][r_idx]
            pairwise_rows.append(
                {
                    "left_seed": left_seed,
                    "right_seed": right_seed,
                    "receptor": receptor,
                    "top_k": top_k,
                    "intersection": len(left & right),
                    "jaccard": len(left & right) / len(left | right),
                    "vegf_receptor": receptor.casefold() in vegf_set,
                }
            )

    consensus_rows = []
    min_seeds = math.ceil(0.8 * len(arrays))
    for r_idx, receptor in enumerate(receptor_names):
        counts = np.zeros(len(target_names), dtype=int)
        mean_weight = np.zeros(len(target_names), dtype=float)
        for seed, weights in arrays.items():
            counts[list(top[seed][r_idx])] += 1
            mean_weight += weights[r_idx]
        mean_weight /= len(arrays)
        for t_idx in np.flatnonzero(counts >= min_seeds):
            consensus_rows.append(
                {
                    "receptor": receptor,
                    "target": target_names[t_idx],
                    "seeds_in_top20": int(counts[t_idx]),
                    "mean_weight": float(mean_weight[t_idx]),
                    "vegf_receptor": receptor.casefold() in vegf_set,
                }
            )
    return ReceptorTargetStability(
        pairwise=pd.DataFrame(pairwise_rows),
        consensus_edges=pd.DataFrame(consensus_rows),
    )


def _rank_concordance(rankings: pd.DataFrame, seeds: Sequence[int]) -> pd.DataFrame:
    rows = []
    for seed in seeds:
        left = rankings[
            (rankings["variant"] == "full") & (rankings["seed"] == seed)
        ].set_index("ligand")
        right = rankings[
            (rankings["variant"] == "fixed_database") & (rankings["seed"] == seed)
        ].set_index("ligand")
        common = sorted(set(left.index) & set(right.index))
        left_calls = set(left.loc[left["called"]].index)
        right_calls = set(right.loc[right["called"]].index)
        union = left_calls | right_calls
        rows.append(
            {
                "comparison": "full_vs_fixed_database",
                "left_variant": "full",
                "right_variant": "fixed_database",
                "seed": seed,
                "rank_spearman": float(
                    left.loc[common, "rank"].corr(
                        right.loc[common, "rank"], method="spearman"
                    )
                ),
                "top25_overlap": len(
                    set(left.nsmallest(25, "rank").index)
                    & set(right.nsmallest(25, "rank").index)
                ),
                "call_jaccard": (
                    len(left_calls & right_calls) / len(union) if union else 1.0
                ),
            }
        )
    return pd.DataFrame(rows)


def evaluate_ablation(
    run_paths: Mapping[tuple[str, int], str | Path],
    mouse_adata: ad.AnnData | str | Path,
    training_indices: Sequence[int] | np.ndarray,
) -> AblationEvaluation:
    """Evaluate matched full (learned_dense) and fixed_database ablation runs."""
    seeds = tuple(sorted({int(seed) for _, seed in run_paths}))
    ranking_frames: list[pd.DataFrame] = []
    learned_weights: dict[int, np.ndarray] = {}
    reference_state: dict[str, Any] | None = None

    for variant in VARIANTS:
        for seed in seeds:
            run_dir = Path(run_paths[(variant, seed)])
            with np.load(run_dir / "state.npz", allow_pickle=False) as state:
                ligands = tuple(str(value) for value in state["ligands"])
                receptors = tuple(str(value) for value in state["receptors"])
                targets = tuple(str(value) for value in state["targets"])
                weights = np.asarray(
                    state["effective_receptor_target_weights"], dtype=float
                )
                if reference_state is None:
                    reference_state = {
                        "ligands": ligands,
                        "receptors": receptors,
                        "targets": targets,
                        "mean_ligand": np.asarray(state["mean_ligand"], dtype=float),
                        "ligand_receptor_matrix": np.asarray(
                            state["ligand_receptor_matrix"], dtype=float
                        ),
                    }
            table = pd.read_parquet(run_dir / "ligand_results.parquet").set_index(
                "ligand"
            )
            ranked = rank_ligand_scores(
                ligands,
                table.loc[list(ligands), "delta_h_mean"].to_numpy(dtype=float),
                variant=variant,
                seed=seed,
                aggregation="delta_h",
            )
            ranked["called"] = ranked["ligand"].map(table["called"].astype(bool))
            ranking_frames.append(ranked)
            if variant == "full":
                learned_weights[seed] = weights

    assert reference_state is not None
    adata = (
        ad.read_h5ad(mouse_adata)
        if isinstance(mouse_adata, (str, Path))
        else mouse_adata
    )
    lookup = {
        str(gene).casefold(): index for index, gene in enumerate(adata.var_names)
    }
    columns = [lookup[r.casefold()] for r in reference_state["receptors"]]
    receptor_means = np.asarray(
        adata.X[np.asarray(training_indices, dtype=int)][:, columns].mean(axis=0)
    ).ravel()

    ranking_frames.append(
        mass_action_ranking_table(
            reference_state["ligands"],
            reference_state["receptors"],
            reference_state["mean_ligand"],
            reference_state["ligand_receptor_matrix"],
            receptor_means,
        )
    )
    rankings = pd.concat(ranking_frames, ignore_index=True)

    summary = summarize_ligand_rankings(rankings)
    call_rows = []
    fitted = rankings[rankings["variant"].isin(VARIANTS)]
    for (variant, seed), group in fitted.groupby(["variant", "seed"], sort=False):
        indexed = group.set_index(group["ligand"].str.upper())
        call_rows.append(
            {
                "variant": variant,
                "seed": seed,
                "called_ligands": int(group["called"].sum()),
                "supported_called": int(
                    indexed.loc[list(SUPPORTED_LIGANDS), "called"].sum()
                ),
                "vegf_called": int(indexed.loc[list(VEGF_LIGANDS), "called"].sum()),
            }
        )
    summary = summary.merge(pd.DataFrame(call_rows), on=["variant", "seed"], how="left")

    effects = component_effects(summary)
    concordance = _rank_concordance(rankings, seeds)
    stability = receptor_target_stability(
        reference_state["receptors"],
        reference_state["targets"],
        learned_weights,
        top_k=20,
    )
    return AblationEvaluation(
        ligand_rankings=rankings,
        seed_summary=summary,
        component_effects=effects,
        rank_concordance=concordance,
        receptor_target_stability=stability.pairwise,
        consensus_receptor_target_edges=stability.consensus_edges,
    )
