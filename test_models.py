import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import pytest

from data.acquisition.synthetic_generator import generate_all, SyntheticDataConfig
from data.features.clinical_features import build_patient_feature_table
from models.clinical_nlp.clinical_embedder import build_notes_corpus, ClinicalEmbedder, extract_entities
from models.graph_network.graph_features import (
    build_comorbidity_graph, build_drug_interaction_graph, build_graph_features,
)
from models.survival.survival_models import (
    simulate_time_to_readmission, fit_cox_model, fit_deepsurv, fit_dynamic_deephit,
)
from models.tabular.gbm_models import train_xgb_cost_model, evaluate_cost_model, FEATURE_COLS, TARGET_COL
from models.ensemble.stacking_ensemble import build_level0_predictions, fit_meta_learner, ensemble_predict


@pytest.fixture(scope="module")
def small_data():
    tables = generate_all(SyntheticDataConfig(n_patients=1200))
    pf = build_patient_feature_table(tables)
    return tables, pf


def test_notes_corpus_and_ner(small_data):
    tables, pf = small_data
    notes = build_notes_corpus(pf, tables["diagnoses"], tables["medications"])
    assert len(notes) == len(pf)
    ents = extract_entities(notes.iloc[0]["note_text"])
    assert "condition" in ents and "medication" in ents


def test_clinical_embedder_fit_predict(small_data):
    tables, pf = small_data
    notes = build_notes_corpus(pf, tables["diagnoses"], tables["medications"])
    merged = notes.merge(pf[["patient_id", TARGET_COL]], on="patient_id")
    emb = ClinicalEmbedder(n_components=16).fit(merged["note_text"], merged[TARGET_COL])
    preds = emb.predict_cost_signal(merged["note_text"])
    assert len(preds) == len(merged)
    assert (preds >= 0).all()


def test_comorbidity_graph_has_edges(small_data):
    tables, pf = small_data
    g = build_comorbidity_graph(tables["diagnoses"])
    assert g.number_of_nodes() > 0
    assert g.number_of_edges() > 0


def test_ddi_graph_has_known_pair():
    g = build_drug_interaction_graph()
    assert g.has_edge("metformin", "lisinopril")


def test_graph_features_output(small_data):
    tables, pf = small_data
    gf = build_graph_features(pf, tables["diagnoses"], tables["medications"])
    assert len(gf) == len(pf)
    assert (gf["graph_comorbidity_synergy"] >= 0).all()


def test_survival_cox_fits_and_scores(small_data):
    tables, pf = small_data
    surv = simulate_time_to_readmission(pf)
    cph, c_index = fit_cox_model(surv)
    assert 0.5 <= c_index <= 1.0  # better than random


def test_deepsurv_fits_and_improves_on_random(small_data):
    tables, pf = small_data
    surv = simulate_time_to_readmission(pf)
    net, c_index = fit_deepsurv(surv, epochs=150)
    assert 0.5 <= c_index <= 1.0
    assert net.history[-1] <= net.history[0]  # loss decreased during training


def test_dynamic_deephit_fits_and_improves_on_random(small_data):
    tables, pf = small_data
    surv = simulate_time_to_readmission(pf)
    net, c_index = fit_dynamic_deephit(surv, tables["labs"], epochs=150)
    assert 0.5 <= c_index <= 1.0
    assert net.history[-1] <= net.history[0]


def test_xgb_cost_model_trains_and_evaluates(small_data):
    tables, pf = small_data
    model = train_xgb_cost_model(pf)
    metrics = evaluate_cost_model(model, pf)
    assert 0.0 <= metrics["mape"] < 5.0
    assert metrics["predictive_ratio"] > 0


def test_ensemble_pipeline_runs(small_data):
    tables, pf = small_data
    notes = build_notes_corpus(pf, tables["diagnoses"], tables["medications"])
    merged = notes.merge(pf, on="patient_id")
    emb = ClinicalEmbedder(n_components=16).fit(merged["note_text"], merged[TARGET_COL])
    nlp_signal = emb.predict_cost_signal(merged["note_text"])
    gf = build_graph_features(pf, tables["diagnoses"], tables["medications"])
    pf2 = pf.merge(gf, on="patient_id")
    graph_cols = ["graph_comorbidity_synergy", "graph_polypharmacy_risk", "graph_condition_centrality"]

    level0 = build_level0_predictions(pf2, nlp_signal, graph_cols, n_splits=3)
    meta = fit_meta_learner(level0, pf2[TARGET_COL])
    preds = ensemble_predict(meta, level0)
    assert len(preds) == len(pf2)
    assert (preds >= 0).all()
