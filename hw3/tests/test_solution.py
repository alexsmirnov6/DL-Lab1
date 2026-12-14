import math
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader

from modules.tokenization import BPETokenizer, SmilesTokenizer
from modules.embeddings import sinusoidal_positional_encoding, LearnablePositionalEmbedding, collate_fn, TokenEmbeddingPipeline
from modules.attention import scaled_dot_product_attention, MultiHeadAttention
from modules.transformer import TransformerEncoder, TransformerEncoderBlock
from modules.text_classifier import TextClassifier, masked_mean_pooling
from bonus.b1_drift import DriftDetector, extract_embeddings, mmd_rbf, cosine_centroid_distance, sliced_wasserstein_distance


@pytest.mark.parametrize('size', [1, 12, 30, 200])
def test_bpe_roundtrip_and_refit(size):
    tok = BPETokenizer()
    with pytest.raises(RuntimeError):
        tok.encode('word')
    corpus = ['low lower lowest', 'новый новый текст', 'a aa aaa', '  low   текст  ']
    tok.fit(corpus, size)
    for text in corpus:
        assert tok.decode(tok.encode(text)) == ' '.join(text.split())
    vocab = tok.vocab
    vocab.clear()
    assert tok.vocab
    with pytest.raises(KeyError):
        tok.encode('😀')
    with pytest.raises(KeyError):
        tok.decode([-1])
    tok.fit(['xx'], 10)
    assert tok.decode(tok.encode('xx')) == 'xx'
    assert all('l' not in key for key in tok.vocab)


def test_smiles():
    tok = SmilesTokenizer()
    with pytest.raises(RuntimeError):
        tok.decode([])
    corpus = ['CC(=O)[O-]', 'ClCBr', 'N[C@@H](C)C(=O)O', '[nH]1cccc1', 'C%12CC%12']
    tok.fit(corpus)
    assert list(tok.vocab)[:4] == tok.SPECIAL_TOKENS
    assert list(tok.vocab)[4:] == sorted(list(tok.vocab)[4:])
    for text in corpus:
        assert tok.decode(tok.encode(text)) == text
    assert tok.encode('Z', False) == [1]
    assert tok.decode([999]) == ''


@pytest.mark.parametrize('dim', [1, 2, 7, 16])
def test_positions(dim):
    pe = sinusoidal_positional_encoding(11, dim)
    expected = torch.tensor([[math.sin(p / 10000 ** (2 * (j // 2) / dim)) if j % 2 == 0
                              else math.cos(p / 10000 ** (2 * (j // 2) / dim))
                              for j in range(dim)] for p in range(11)])
    torch.testing.assert_close(pe, expected)
    learn = LearnablePositionalEmbedding(11, dim)
    x = torch.zeros(2, 8, dim)
    learn(x).sum().backward()
    assert all(p.grad is not None for p in learn.parameters())
    with pytest.raises(ValueError):
        learn(torch.zeros(1, 12, dim))


@pytest.mark.parametrize('args', [(0, 3), (3, 0), (-1, 1)])
def test_invalid_positions(args):
    with pytest.raises(ValueError):
        sinusoidal_positional_encoding(*args)
    with pytest.raises(ValueError):
        LearnablePositionalEmbedding(*args)


def test_collate_empty_and_real_pad_id():
    ids, mask = collate_fn([[0, 2], [], [4]], pad_id=0)
    assert ids.dtype == torch.long and mask.dtype == torch.bool
    assert mask.tolist() == [[True, True], [False, False], [True, False]]
    assert collate_fn([[], []])[0].shape == (2, 0)
    with pytest.raises(ValueError):
        collate_fn([])


@pytest.mark.parametrize('kind', ['sinusoidal', 'learnable'])
def test_embedding_order(kind):
    pipeline = TokenEmbeddingPipeline(20, 7, 10, kind, dropout=0)
    ids = torch.tensor([[1, 2, 0]])
    x = pipeline.token_embedding(ids) * math.sqrt(7)
    x = x + pipeline.pe[:3] if kind == 'sinusoidal' else pipeline.position_embedding(x)
    torch.testing.assert_close(pipeline(ids), pipeline.norm(x))
    assert 'pe' not in pipeline.state_dict()
    with pytest.raises(ValueError):
        pipeline(torch.ones(1, 11, dtype=torch.long))


@pytest.mark.parametrize('leading', [(), (2,), (2, 3)])
def test_attention_against_pytorch(leading):
    torch.manual_seed(9)
    q = torch.randn(*leading, 3, 4, dtype=torch.double, requires_grad=True)
    k = torch.randn(*leading, 5, 4, dtype=torch.double, requires_grad=True)
    v = torch.randn(*leading, 5, 6, dtype=torch.double, requires_grad=True)
    mask = torch.tensor([[True, False, True, True, False]])
    actual, weights = scaled_dot_product_attention(q, k, v, mask)
    expected = nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    torch.testing.assert_close(actual, expected)
    assert (weights[..., [1, 4]] == 0).all()
    torch.testing.assert_close(weights.sum(-1), torch.ones_like(weights.sum(-1)))
    actual.sum().backward()
    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in (q, k, v))


@pytest.mark.parametrize('heads', [1, 2, 4])
def test_mha_reference(heads):
    model = MultiHeadAttention(8, heads).double()
    reference = nn.MultiheadAttention(8, heads, dropout=0, batch_first=True).double()
    with torch.no_grad():
        reference.in_proj_weight.copy_(torch.cat([model.w_q.weight, model.w_k.weight, model.w_v.weight]))
        reference.in_proj_bias.copy_(torch.cat([model.w_q.bias, model.w_k.bias, model.w_v.bias]))
        reference.out_proj.load_state_dict(model.w_o.state_dict())
    q, k, v = torch.randn(2, 3, 8).double(), torch.randn(2, 5, 8).double(), torch.randn(2, 5, 8).double()
    mask = torch.tensor([[True, True, True, False, False]]).expand(2, -1)
    expected = reference(q, k, v, key_padding_mask=~mask)[0]
    torch.testing.assert_close(model(q, k, v, mask[:, None]), expected)
    assert sum(p.numel() for p in model.parameters()) == 4 * 8**2 + 4 * 8


def test_block_residual_and_gradients():
    block = TransformerEncoderBlock(8, 2, 16, dropout=0)
    x = torch.randn(2, 5, 8, requires_grad=True)
    block(x).square().sum().backward()
    assert all(p.grad is not None for p in block.parameters())
    with torch.no_grad():
        for module in block.modules():
            if isinstance(module, nn.Linear):
                module.weight.zero_()
                module.bias.zero_()
    torch.testing.assert_close(block(x), x)


@pytest.mark.parametrize('pooling', ['mean', 'cls'])
def test_classifier_padding_and_parameters(pooling):
    model = TextClassifier(30, 4, d_model=8, num_heads=2, d_ff=16, pooling=pooling).eval()
    a = torch.tensor([[1, 2, 3]])
    b = torch.tensor([[1, 2, 3, 0, 0]])
    torch.testing.assert_close(model(a), model(b), atol=1e-6, rtol=1e-5)
    assert sum(p.numel() for p in model.parameters()) == sum(p.numel() for p in model.encoder.parameters()) + 8*4+4
    model(a).square().sum().backward()
    assert model.encoder.embedding.token_embedding.weight.grad.abs().sum() > 0


def test_pooling_empty_gradient_and_shapes():
    hidden = torch.randn(2, 3, 4, requires_grad=True)
    mask = torch.tensor([[True, False, True], [False, False, False]])
    pooled = masked_mean_pooling(hidden, mask)
    torch.testing.assert_close(pooled[0], hidden[0, [0, 2]].mean(0))
    assert pooled[1].eq(0).all()
    pooled.sum().backward()
    assert hidden.grad[0, 1].eq(0).all()
    for invalid in [torch.ones(2, 4), torch.ones(3), torch.ones(2, 3, 1)]:
        with pytest.raises(ValueError):
            masked_mean_pooling(hidden, invalid)


def test_pretrained_freezing_and_mask():
    from scripts import train_text as train
    from transformers import BertConfig, BertModel
    for frozen in (True, False):
        backbone = BertModel(BertConfig(vocab_size=30, hidden_size=12, num_hidden_layers=1,
                                       num_attention_heads=3, intermediate_size=24))
        with patch.object(train.AutoModel, 'from_pretrained', return_value=backbone):
            model = train.get_pretrained_encoder(4, frozen).eval()
        for name, parameter in model.named_parameters():
            assert parameter.requires_grad == (not frozen or name.startswith('head.'))
        a = torch.tensor([[1, 2, 3]])
        b = torch.tensor([[1, 2, 3, 0, 0]])
        torch.testing.assert_close(model(a, a != 0), model(b, b != 0), atol=1e-6, rtol=1e-5)


def test_training_decreases_loss_and_is_reproducible():
    from scripts.train_text import batch_collate, train
    torch.set_num_threads(2)
    data = [([1], 0), ([2], 1)] * 16
    loader = DataLoader(data, batch_size=8, shuffle=True, collate_fn=lambda b: batch_collate(b, 0))
    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = nn.Embedding(3, 2)
        def forward(self, ids, mask):
            return self.embedding(ids[:, 0])
    histories = []
    for _ in range(2):
        torch.manual_seed(12)
        histories.append(train(Tiny(), loader, loader, epochs=5, lr=.1, device='cpu'))
    assert histories[0] == histories[1]
    assert histories[0]['train_loss'][-1] < histories[0]['train_loss'][0]


@pytest.mark.parametrize('metric', [mmd_rbf, cosine_centroid_distance, sliced_wasserstein_distance])
def test_distance_properties(metric):
    torch.manual_seed(8)
    x, y = torch.randn(13, 4, dtype=torch.double), torch.randn(19, 4, dtype=torch.double) + 2
    kwargs = {'seed': 17} if metric == sliced_wasserstein_distance else {}
    assert metric(x, x, **kwargs).abs() < 1e-10
    assert metric(x, y, **kwargs) > 0
    torch.testing.assert_close(metric(x, y, **kwargs), metric(y, x, **kwargs))
    with pytest.raises(ValueError):
        metric(x[:0], y, **kwargs)
    with pytest.raises(ValueError):
        metric(x, y[:, :2], **kwargs)


def test_mmd_direct_formula_and_swd_rng():
    x = torch.tensor([[0.], [1.]], dtype=torch.double)
    y = torch.tensor([[2.], [3.], [4.]], dtype=torch.double)
    kernel = lambda a, b: torch.exp(-.5 * (a[:, None] - b[None, :]).square().sum(-1))
    expected = kernel(x, x).mean() + kernel(y, y).mean() - 2*kernel(x, y).mean()
    torch.testing.assert_close(mmd_rbf(x, y, .5), expected)
    state = torch.random.get_rng_state()
    a = sliced_wasserstein_distance(x, y, seed=3)
    assert torch.equal(state, torch.random.get_rng_state())
    torch.testing.assert_close(a, sliced_wasserstein_distance(x, y, seed=3))


def test_extractor_restores_mode_on_success_and_failure():
    model = TransformerEncoder(20, 8, 2, 16, 1, 10)
    ids = torch.tensor([[1, 2, 0]])
    for training in (True, False):
        model.train(training)
        assert not extract_embeddings(model, ids, ids != 0).requires_grad
        assert model.training == training
        with patch.object(model, 'forward', side_effect=RuntimeError('test')):
            with pytest.raises(RuntimeError):
                extract_embeddings(model, ids, ids != 0)
        assert model.training == training


def test_detector_threshold_and_full_scan():
    ref = torch.zeros(100, 2)
    detector = DriftDetector(metric='mmd', window_size=10, step=5, threshold=.1, metric_kwargs={'gamma': 1.})
    with pytest.raises(RuntimeError):
        detector.detect(ref)
    detector.fit(ref)
    assert not detector.detect(ref)['drift_detected']
    assert detector.detect(ref[:3])['distances'] == []
    stream = torch.cat([ref[:30], torch.ones(30, 2) * 5])
    result = detector.detect(stream)
    assert result['drift_detected'] and result['drift_index'] == 25
    assert len(result['distances']) == 11
    auto = DriftDetector(window_size=10)
    auto.fit(ref)
    assert auto._fitted_threshold == 0
    with pytest.raises(ValueError):
        auto.fit(ref[:19])


def test_dataloaders_and_fast_subsets():
    from scripts import train_text as train
    from datasets import Dataset
    split = Dataset.from_dict({'id': [str(i) for i in range(600)], 'text': ['a']*600, 'label': ['alarm']*600})
    class Tokenizer:
        pad_token_id = 0
        def __call__(self, texts, **kwargs):
            return {'input_ids': [[1, 2]] * len(texts)}
    with patch.object(train, 'load_dataset', return_value={k: split for k in ('train', 'validation', 'test')}):
        loaders = train.get_dataloaders(Tokenizer(), batch_size=7, num_workers=0, fast=True)
    assert [len(loader.dataset) for loader in loaders] == [512, 256, 256]
    assert loaders[0].drop_last and not loaders[1].drop_last and not loaders[2].drop_last
    batch = next(iter(loaders[0]))
    assert batch['attention_mask'].dtype == torch.bool
    assert batch['labels'].dtype == torch.long
