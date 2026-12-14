"""Раздел 4N. Классификация текста на своем Transformer encoder.

Функции и классы:
    masked_mean_pooling - среднее скрытых состояний по настоящим токенам
                          (задание 4.1N)
    TextClassifier      - TransformerEncoder -> pooling -> Linear
                          (задание 4.1N)
"""

from __future__ import annotations

import torch
import torch.nn as nn

from modules.transformer import TransformerEncoder


# ======================================================================
# Задание 4.1N. Masked mean pooling и TextClassifier
# ======================================================================

def masked_mean_pooling(
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """Усредняет скрытые состояния только по настоящим токенам.

    Encoder возвращает по вектору на каждую позицию, включая паддинг.
    Если усреднить по всем позициям, на предсказание начнет влиять длина
    паддинга: одна и та же фраза в батчах с разной максимальной длиной
    получит разные эмбеддинги. Поэтому сумму векторов настоящих токенов
    делим на их число.

    Алгоритм:
        1. Проверьте формы: ``hidden_states`` должен быть 3D
           ``(B, L, D)``, ``attention_mask`` - 2D ``(B, L)``, оси ``B``
           и ``L`` у них совпадают. Иначе бросьте ``ValueError``
           с реальными формами в тексте сообщения.
        2. Приведите маску к типу скрытых состояний и форме ``(B, L, 1)``:
           ``mask = attention_mask.unsqueeze(-1).to(hidden_states.dtype)``.
        3. Сумма по настоящим токенам:
           ``(hidden_states * mask).sum(dim=1)`` -> ``(B, D)``.
        4. Число настоящих токенов: ``mask.sum(dim=1)`` -> ``(B, 1)``.
           Зажмите его снизу единицей (``.clamp(min=1)``). У строки без
           единого настоящего токена сумма равна нулю, поэтому результат
           будет нулевым вектором, а не ``NaN`` от деления 0 / 0.
        5. Верните сумму, деленную на число токенов.

    Все операции векторизованы: циклы по батчу не нужны. Градиент течет
    в ``hidden_states`` сам, ничего отдельно делать не надо.

    Пример::

        hidden = torch.tensor([[[1.0], [3.0], [100.0]]])  # (1, 3, 1)
        mask = torch.tensor([[True, True, False]])        # (1, 3)
        masked_mean_pooling(hidden, mask)                 # tensor([[2.]])

    Args:
        hidden_states: Тензор ``(batch_size, seq_len, d_model)``.
        attention_mask: Тензор ``(batch_size, seq_len)``, ``torch.bool``.
            ``True`` - настоящий токен, ``False`` - паддинг.

    Returns:
        Тензор ``(batch_size, d_model)``.

    Raises:
        ValueError: Если ``hidden_states`` не 3D, ``attention_mask`` не 2D
            или оси ``B``, ``L`` у них не совпадают.
    """
    if hidden_states.ndim != 3 or attention_mask.ndim != 2 or hidden_states.shape[:2] != attention_mask.shape:
        raise ValueError(f'Incompatible shapes: {hidden_states.shape}, {attention_mask.shape}')
    mask = attention_mask.unsqueeze(-1).to(hidden_states.dtype)
    return (hidden_states * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)


class TextClassifier(nn.Module):
    """Классификатор текста: ``TransformerEncoder`` -> pooling -> ``Linear``.

    Та же схема, что у BERT-классификаторов, только encoder ваш
    (задание 3.2) и обучается с нуля. ``TransformerEncoder`` уже содержит
    внутри ``TokenEmbeddingPipeline`` (token-эмбеддинг + позиционное
    кодирование + LayerNorm + dropout), поэтому на вход подаются сырые
    id токенов, отдельный слой эмбеддингов не нужен.

    Encoder возвращает ``(B, L, d_model)``, а голове нужен один вектор
    на текст. Два способа его получить:
        - ``"mean"``: среднее по настоящим токенам
          (``masked_mean_pooling``)
        - ``"cls"``: вектор первой позиции ``hidden[:, 0]``. Токенизатор
          rubert-tiny2 ставит туда служебный токен ``[CLS]``, и через
          self-attention он собирает информацию со всей фразы

    Пример::

        model = TextClassifier(vocab_size=1000, num_classes=18)
        input_ids = torch.randint(1, 1000, (4, 16))  # (B, L), паддинга нет
        logits = model(input_ids)                     # (4, 18)

    Атрибуты класса:
        _VALID_POOLING: Допустимые значения ``pooling``.

    Args:
        vocab_size: Размер словаря токенизатора.
        num_classes: Число классов (18 сценариев MASSIVE).
        d_model: Размерность модели.
        num_heads: Число голов внимания.
        d_ff: Внутренняя размерность FFN.
        num_layers: Число блоков encoder.
        max_len: Максимальная длина последовательности для PE.
        dropout: Вероятность dropout (в encoder и перед головой).
        pad_idx: Индекс паддинг-токена.
        pooling: ``"mean"`` или ``"cls"``.

    Raises:
        ValueError: Если ``pooling`` не ``"mean"`` и не ``"cls"``.
    """

    _VALID_POOLING = ("mean", "cls")

    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        d_model: int = 128,
        num_heads: int = 4,
        d_ff: int = 256,
        num_layers: int = 2,
        max_len: int = 128,
        dropout: float = 0.1,
        pad_idx: int = 0,
        pooling: str = "mean",
    ) -> None:
        """Создает encoder, dropout и классификационную голову.

        Подсказки:
            - Проверьте ``pooling``: допустимы только значения из
              ``_VALID_POOLING``, иначе бросьте ``ValueError`` (в
              ``__init__``, а не в ``forward``)
            - Сохраните ``self.pooling`` и ``self.pad_idx``: ``pad_idx``
              понадобится в ``forward``, если маску не передали
            - ``self.encoder = TransformerEncoder(vocab_size, d_model,
              num_heads, d_ff, num_layers, max_len, dropout, pad_idx)``
              (задание 3.2, уже импортирован в начале файла)
            - ``self.dropout = nn.Dropout(dropout)``
            - ``self.head = nn.Linear(d_model, num_classes)``

        Других обучаемых слоев не добавляйте: число параметров модели
        должно быть равно числу параметров encoder
        + ``d_model * num_classes + num_classes``.

        Не забудьте вызвать ``super().__init__()``.

        Args:
            vocab_size: Размер словаря.
            num_classes: Число классов.
            d_model: Размерность модели.
            num_heads: Число голов.
            d_ff: Размерность FFN.
            num_layers: Число блоков.
            max_len: Макс. длина последовательности.
            dropout: Вероятность dropout.
            pad_idx: Индекс паддинг-токена.
            pooling: ``"mean"`` или ``"cls"``.

        Raises:
            ValueError: Если ``pooling`` не входит в ``_VALID_POOLING``.
        """
        super().__init__()
        if pooling not in self._VALID_POOLING:
            raise ValueError(f'Unknown pooling: {pooling}')
        self.pooling = pooling
        self.pad_idx = pad_idx
        self.encoder = TransformerEncoder(vocab_size, d_model, num_heads, d_ff, num_layers, max_len, dropout, pad_idx)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(d_model, num_classes)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Возвращает логиты классов для батча токенизированных текстов.

        Алгоритм:
            1. **Маска.** Если ``attention_mask is None``, постройте ее
               из паддинга: ``attention_mask = input_ids != self.pad_idx``
               -> ``(B, L)``, ``torch.bool``.
            2. **Encoder.** ``hidden = self.encoder(input_ids, attention_mask)``
               -> ``(B, L, d_model)``. Маску передавайте 2D: до
               ``(B, 1, L)`` ее расширит сам encoder (задание 3.2).
            3. **Pooling** -> ``(B, d_model)``:
               - ``"cls"``: ``hidden[:, 0]``
               - ``"mean"``: ``masked_mean_pooling(hidden, attention_mask)``
            4. **Голова.** ``self.dropout`` -> ``self.head``
               -> ``(B, num_classes)``.

        Softmax в конце не нужен: ``nn.CrossEntropyLoss`` сам применяет
        log-softmax к логитам.

        Args:
            input_ids: ``(batch_size, seq_len)``, ``torch.long``.
            attention_mask: ``(batch_size, seq_len)``, ``torch.bool``.
                ``True`` - настоящий токен, ``False`` - паддинг.
                ``None`` - маска строится как ``input_ids != pad_idx``.

        Returns:
            Логиты ``(batch_size, num_classes)``.
        """
        if attention_mask is None:
            attention_mask = input_ids != self.pad_idx
        hidden = self.encoder(input_ids, attention_mask)
        pooled = hidden[:, 0] if self.pooling == 'cls' else masked_mean_pooling(hidden, attention_mask)
        return self.head(self.dropout(pooled))
