from functools import cache

import numpy as np

from metrics.affiliation.generics import convert_vector_to_events
from metrics.affiliation.metrics import pr_from_events
from metrics.f1_score_f1_pa import event_f1, get_accuracy_precision_recall_fscore, get_adjust_F1PA
from metrics.Matthews_correlation_coefficient import MCC
from metrics.vus.metrics import get_range_vus_roc


POINT_METRICS = ("accuracy", "precision", "recall", "f1_score", "f05_score", "tp", "fp", "fn", "tn")
RANGE_METRICS = ("R_AUC_ROC", "R_AUC_PR", "VUS_ROC", "VUS_PR")
AFFILIATION_METRICS = ("Affiliation precision", "Affiliation recall")
PA_METRICS = ("accuracy", "precision", "recall", "f1_score", "latency")
METRIC_NAMES = frozenset((*POINT_METRICS, *RANGE_METRICS, *AFFILIATION_METRICS, "Event F1", "MCC",
                          *("pa_" + name for name in (*PA_METRICS, *AFFILIATION_METRICS, "Event F1", "MCC"))))


def combine_all_evaluation_scores(pred_scores, y_test, threshold, window_size=100, *, metrics=None):
    """Run the selected metrics on the supplied scores and labels."""
    scores, labels = np.asarray(pred_scores), np.asarray(y_test)
    decisions = (scores >= threshold).astype(np.int32)

    @cache
    def truth_events():
        return convert_vector_to_events(labels)

    @cache
    def point_scores():
        return get_accuracy_precision_recall_fscore(labels, decisions)

    @cache
    def range_scores():
        if np.unique(labels).size == 2:
            return get_range_vus_roc(scores, labels, window_size)
        return dict.fromkeys(RANGE_METRICS)

    @cache
    def adjusted():
        predictions = decisions.copy()
        return predictions, get_adjust_F1PA(predictions, labels)

    @cache
    def affiliation(point_adjusted=False):
        if not truth_events():
            return {"precision": None, "recall": None}
        predictions = adjusted()[0] if point_adjusted else decisions
        return pr_from_events(convert_vector_to_events(predictions), truth_events(), (0, len(labels)))

    methods = {
        **{name: lambda i=i: point_scores()[i] for i, name in enumerate(POINT_METRICS)},
        **{name: lambda name=name: range_scores()[name] for name in RANGE_METRICS},
        "Affiliation precision": lambda: affiliation()["precision"],
        "Affiliation recall": lambda: affiliation()["recall"],
        "Event F1": lambda: event_f1(labels, truth_events(), decisions),
        "MCC": lambda: MCC(labels, decisions),
        **{"pa_" + name: lambda i=i: adjusted()[1][i] for i, name in enumerate(PA_METRICS)},
        "pa_Affiliation precision": lambda: affiliation(True)["precision"],
        "pa_Affiliation recall": lambda: affiliation(True)["recall"],
        "pa_Event F1": lambda: event_f1(labels, truth_events(), adjusted()[0]),
        "pa_MCC": lambda: MCC(labels, adjusted()[0]),
    }
    results = {}
    for name in methods if metrics is None else metrics:
        value = methods[name]()
        results[name] = value.item() if isinstance(value, np.generic) else value
    return results
