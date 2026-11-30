import pytest

from src.classification.contextual_classifier import CONTEXTUAL_CHECKPOINT, load_contextual_classifier
from src.classification.predictor import category_probabilities, load_by_kind
from src.data.loader import LABELS


def test_missing_checkpoint_fails_with_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="checkpoint contextual"):
        load_contextual_classifier(tmp_path / "no_existe.safetensors")


def test_unknown_classifier_kind_is_rejected():
    with pytest.raises(ValueError, match="desconocido"):
        load_by_kind("magia")


def _tiny_classifier():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers import BertConfig, BertForSequenceClassification

    from src.classification.contextual_classifier import ContextualClassifier

    torch.manual_seed(0)
    config = BertConfig(vocab_size=100, hidden_size=16, num_hidden_layers=2, num_attention_heads=2,
                        intermediate_size=32, num_labels=len(LABELS))
    model = BertForSequenceClassification(config).eval()

    class FakeTokenizer:
        def __call__(self, texts, padding=True, truncation=True, max_length=48, return_tensors="pt"):
            ids = torch.tensor([[len(t) % 99 + 1, 2, 3] for t in texts])
            return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

    return ContextualClassifier(FakeTokenizer(), model)


def test_contextual_probabilities_sum_to_one_per_row():
    clf = _tiny_classifier()
    probs = clf.predict_proba(["contraseña", "wifi", "factura"])
    assert probs.shape == (3, len(LABELS))
    assert all(abs(row.sum() - 1.0) < 1e-5 for row in probs)
    assert list(clf.classes_) == list(LABELS)


def test_contextual_works_with_the_shared_scoring_interface():
    clf = _tiny_classifier()
    scores = category_probabilities(clf, "No puedo entrar")
    assert set(scores) == set(LABELS)
    assert abs(sum(scores.values()) - 1.0) < 1e-5


def test_contextual_predict_returns_known_labels():
    clf = _tiny_classifier()
    assert set(clf.predict(["a", "bb", "ccc"])) <= set(LABELS)
