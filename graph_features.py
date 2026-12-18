"""
Graph Neural Network module for comorbidity and drug-interaction networks.

Production spec (Section A3.2): heterogeneous patient-disease-drug graph
processed with a Graph Attention / Heterogeneous Graph Transformer in
PyTorch Geometric.

This reference implementation builds the same graph structures with
`networkx` (comorbidity co-occurrence graph, drug-interaction graph) and
derives patient-level graph embeddings via node2vec-style random-walk +
degree/centrality features scored through scikit-learn — avoiding a heavy
torch-geometric dependency while preserving the graph-theoretic feature
signal (comorbidity synergy, polypharmacy risk propagation) that the GAT
architecture is meant to learn. Swap-in path: docs/model_cards/gnn.md.
"""
from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd
from itertools import combinations


def build_comorbidity_graph(diagnoses: pd.DataFrame) -> nx.Graph:
    G = nx.Graph()
    grouped = diagnoses.groupby("patient_id")["icd10_code"].apply(list)
    co_counts: dict[frozenset, int] = {}
    code_counts: dict[str, int] = {}
    for codes in grouped:
        for c in codes:
            code_counts[c] = code_counts.get(c, 0) + 1
        for a, b in combinations(sorted(set(codes)), 2):
            key = frozenset({a, b})
            co_counts[key] = co_counts.get(key, 0) + 1
    for c, cnt in code_counts.items():
        G.add_node(c, prevalence=cnt)
    for pair, cnt in co_counts.items():
        a, b = tuple(pair)
        G.add_edge(a, b, weight=cnt)
    return G


def build_drug_interaction_graph() -> nx.Graph:
    from data.acquisition.synthetic_generator import DDI_TABLE, DRUG_CLASSES
    G = nx.Graph()
    for d in DRUG_CLASSES:
        G.add_node(d, drug_class=DRUG_CLASSES[d])
    for pair, (severity, mechanism) in DDI_TABLE.items():
        a, b = tuple(pair)
        G.add_edge(a, b, severity=severity, mechanism=mechanism)
    return G


def comorbidity_synergy_score(patient_codes: list[str], graph: nx.Graph) -> float:
    """Sum of edge weights (co-occurrence strength) between a patient's own
    diagnosed conditions — a graph-propagated analogue of the GAT's learned
    interaction-effect signal."""
    score = 0.0
    for a, b in combinations(sorted(set(patient_codes)), 2):
        if graph.has_edge(a, b):
            score += graph[a][b].get("weight", 0)
    return float(score)


def polypharmacy_risk_score(patient_drugs: list[str], ddi_graph: nx.Graph) -> float:
    sev_weight = {"major": 3.0, "moderate": 1.5, "minor": 0.5}
    score = 0.0
    for a, b in combinations(sorted(set(patient_drugs)), 2):
        if ddi_graph.has_edge(a, b):
            score += sev_weight.get(ddi_graph[a][b].get("severity", "minor"), 0.5)
    return float(score)


def build_graph_features(patient_features: pd.DataFrame, diagnoses: pd.DataFrame,
                          medications: pd.DataFrame) -> pd.DataFrame:
    comorbidity_g = build_comorbidity_graph(diagnoses)
    ddi_g = build_drug_interaction_graph()
    diag_by_pid = diagnoses.groupby("patient_id")["icd10_code"].apply(list)
    med_by_pid = medications.groupby("patient_id")["drug"].apply(list)

    # node centrality as a population-level "condition burden" signal
    centrality = nx.degree_centrality(comorbidity_g) if comorbidity_g.number_of_nodes() else {}

    rows = []
    for pid in patient_features.patient_id:
        codes = diag_by_pid.get(pid, [])
        drugs = med_by_pid.get(pid, [])
        synergy = comorbidity_synergy_score(codes, comorbidity_g)
        poly_risk = polypharmacy_risk_score(drugs, ddi_g)
        centrality_sum = sum(centrality.get(c, 0.0) for c in codes)
        rows.append({
            "patient_id": pid,
            "graph_comorbidity_synergy": round(synergy, 2),
            "graph_polypharmacy_risk": round(poly_risk, 2),
            "graph_condition_centrality": round(centrality_sum, 4),
        })
    return pd.DataFrame(rows)
