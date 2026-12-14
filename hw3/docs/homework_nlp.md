# Разбалловка (NLP-вариант)

<table>
  <thead>
    <tr><th>Раздел</th><th>Задание</th><th>Максимальный балл</th></tr>
  </thead>
  <tbody>
    <tr><td><b>1. Токенизация и эмбеддинги</b></td>
        <td>1.1-1.5</td><td align="right">7.5</td></tr>
    <tr><td><b>2. Attention</b></td>
        <td>2.1-2.2</td><td align="right">5.0</td></tr>
    <tr><td><b>3. Transformer</b></td>
        <td>3.1-3.2</td><td align="right">4.0</td></tr>
    <tr><td rowspan="4"><b>4N. Классификация текста (NLP)</b></td>
        <td>4.1N</td><td align="right">1.0</td></tr>
    <tr><td>4.2N</td>  <td align="right">1.0</td></tr>
    <tr><td>4.3N</td>  <td align="right">1.5</td></tr>
    <tr><td><i>Итого</i></td><td align="right"><i>3.5</i></td></tr>
    <tr><td colspan="2"><b>Всего (основная часть)</b></td>
        <td align="right"><b>20.0</b></td></tr>
    <tr><td colspan="2">Бонус (B1 или B3)</td>
        <td align="right">+4.0</td></tr>
  </tbody>
</table>

Разделы 1-3 общие для обоих вариантов: текст заданий в [docs/homework.md](homework.md), проверяет их CI репозитория, как у всех. Раздел 4N заменяет раздел 4 (ViT): делаете либо 4, либо 4N, оба сразу баллов не добавляют. Из бонусов NLP-варианту подходят B1 и B3 ([docs/bonus/README.md](bonus/README.md)), т.к. B2 и B4 строятся на дообученной ViT из задания 4.2.

# Раздел 4N. Классификация текста (NLP-вариант раздела 4)

В разделах 1-3 вы с нуля собрали Transformer encoder: токенизацию, позиционное кодирование, attention, pre-norm блоки. В CV-варианте раздел 4 переносит эти кирпичики на картинки (ViT). NLP-вариант оставляет их на тексте, для которого трансформер и придумали, и проходит ту же лестницу, что и CV: свои кирпичики из разделов 1-3 -> свой классификатор на них, обученный с нуля (4.1N, в CV на этом месте PatchEmbedding) -> предобученный энкодер rubert-tiny2, сначала замороженный (учится только линейная голова), потом дообученный целиком (4.2N, в CV это fine-tuning ViT-Tiny) -> три реальных запуска и сравнение в отчете (4.3N).

Задача - классификация фраз для голосового ассистента: по тексту запроса определить один из 18 сценариев («разбуди меня в девять утра в пятницу» -> alarm, «сделай освещение здесь голубым» -> iot). Токенизатор во всех трех запусках один и тот же (от rubert-tiny2), поэтому сравнение честное: модели видят одинаковые токены, а отличаются архитектурой и тем, с каких весов стартуют. Главный вопрос раздела - сколько дает предобучение, когда размеченных фраз всего 11.5 тыс.

> Как дообучают предобученную модель на классификации текста, подробно разобрано в [главе 3 Hugging Face LLM Course](https://huggingface.co/learn/llm-course/chapter3/1) (бывший NLP Course). В этом задании цикл обучения пишется руками, без `Trainer`, как в [§3.4 A full training loop](https://huggingface.co/learn/llm-course/chapter3/4). Что происходит на пути от текста до логитов классификатора (токенизатор -> энкодер -> голова), показано в [§2.2 Behind the pipeline](https://huggingface.co/learn/llm-course/chapter2/2).

## Практическая часть

### Задание 4.1N. Классификатор на своем TransformerEncoder

**Баллы:** `masked_mean_pooling` 0.4 + `TextClassifier` 0.6

Реализуйте функцию `masked_mean_pooling` и класс `TextClassifier` в файле `modules/text_classifier.py`. Классификатор устроен как BERT-классификаторы: encoder -> один вектор на текст (pooling) -> линейная голова. Только encoder ваш, из задания 3.2, и учится он с нуля.

> Откуда берется `[CLS]` и почему его вектор используют для классификации, написано в [статье BERT](https://arxiv.org/abs/1810.04805) (раздел 3). Альтернатива - усреднить векторы всех настоящих токенов (mean pooling). В [Sentence-BERT](https://arxiv.org/abs/1908.10084) (Reimers, Gurevych, 2019) сравнивают три стратегии (CLS, MEAN, MAX) и по умолчанию берут MEAN.

**Сигнатуры:**

```python
def masked_mean_pooling(
    hidden_states: torch.Tensor,   # (batch_size, seq_len, d_model)
    attention_mask: torch.Tensor,  # (batch_size, seq_len), bool
) -> torch.Tensor:                 # (batch_size, d_model)
    ...


class TextClassifier(nn.Module):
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
        pooling: str = "mean",  # "mean" | "cls"
    ) -> None: ...

    def forward(
        self,
        input_ids: torch.Tensor,                     # (batch_size, seq_len)
        attention_mask: torch.Tensor | None = None,  # (batch_size, seq_len), bool
    ) -> torch.Tensor:                               # (batch_size, num_classes)
        ...
```

**Требования к `masked_mean_pooling`:**

- маска типа `torch.bool`, как в разделах 2-3: `True` - настоящий токен, `False` - паддинг
- результат = сумма `hidden_states` по позициям с `True`, деленная на их число. Перед умножением приведите маску к `hidden_states.dtype` и форме `(B, L, 1)`
- строка без единого настоящего токена -> нулевой вектор, без `NaN`: делитель зажмите снизу единицей (`clamp(min=1)`)
- несогласованные формы -> `ValueError`: `hidden_states` не 3D, `attention_mask` не 2D, не совпадают `B` или `L`
- все векторизовано, без циклов по батчу; градиент должен течь в `hidden_states`
- та же формула есть в бонусе B3, там она приведена кодом

**Требования к `TextClassifier`:**

- атрибуты строго с такими именами:
  - `self.encoder = TransformerEncoder(vocab_size, d_model, num_heads, d_ff, num_layers, max_len, dropout, pad_idx)` из задания 3.2 (импорт `from modules.transformer import TransformerEncoder` уже есть в шаблоне)
  - `self.dropout = nn.Dropout(dropout)`
  - `self.head = nn.Linear(d_model, num_classes)`
  - `self.pooling`, `self.pad_idx`
- `pooling` только `"mean"` или `"cls"`, иначе `ValueError` прямо в `__init__`
- `forward`:
  1. если `attention_mask is None`, постройте ее сами: `attention_mask = input_ids != self.pad_idx`
  2. `hidden = self.encoder(input_ids, attention_mask)` -> `(B, L, d_model)`. Маску передавайте 2D, до `(B, 1, L)` ее расширяет сам encoder (задание 3.2)
  3. pooling -> `(B, d_model)`: `"cls"` = `hidden[:, 0]` (на первую позицию токенизатор rubert-tiny2 ставит `[CLS]`), `"mean"` = `masked_mean_pooling(hidden, attention_mask)`
  4. `self.dropout` -> `self.head` -> логиты `(B, num_classes)`. Softmax не нужен: `nn.CrossEntropyLoss` применяет log-softmax сам
- других обучаемых слоев нет: число параметров = параметры encoder + `d_model * num_classes + num_classes`. Отдельный `nn.Embedding` не нужен, эмбеддинги уже внутри `TransformerEncoder` (`TokenEmbeddingPipeline` из задания 1.5)

**Датасет:** не требуется. Автотесты используют случайные тензоры и проверяют:

- `masked_mean_pooling`: совпадение с ручным средним, нулевые векторы без `NaN` для пустых строк, `ValueError` на неверных формах, градиент
- `TextClassifier`: имена атрибутов и аргументы encoder, значения по умолчанию, `ValueError` на неизвестный `pooling`, форму логитов для `"mean"` и `"cls"`, маску из `pad_idx` при `attention_mask=None`, что `"cls"` берет позицию 0, порядок pooling -> dropout -> head, число параметров, что градиент доходит до эмбеддингов encoder
- что в режиме `eval()` одна и та же фраза с разным числом паддинг-токенов в конце дает одинаковые логиты

В тестах 4.1N `TransformerEncoder` подменяется эталонным, поэтому ошибка в разделе 3 не обнулит 4.1N. В реальном запуске `--model scratch` (задание 4.3N) работает уже ваш encoder.

---

### Задание 4.2N. rubert-tiny2: замороженный и дообученный

**Баллы:** `batch_collate` + `get_dataloaders` 0.3, `PretrainedTextClassifier` + `get_pretrained_encoder` 0.3, `train` 0.4

Модель из 4.1N учится с нуля: все ее ~11 млн параметров стартуют со случайных весов, причем ~10.7 млн из них - матрица эмбеддингов (словарь 83 828 токенов × 128). А размеченных фраз всего 11.5 тыс. На практике так обычно не делают: берут энкодер, уже предобученный на больших объемах текста, и дообучают его под задачу. Это тот же transfer learning, что и с ViT-Tiny в CV-варианте.

Энкодер - [`cointegrated/rubert-tiny2`](https://huggingface.co/cointegrated/rubert-tiny2): маленький BERT для русского языка (3 слоя, hidden 312, 12 голов, WordPiece-словарь на 83 828 токенов, лицензия MIT). Он был среди предложенных моделей в NLP-варианте ДЗ2. Внутри те же блоки, что вы написали в разделах 1-3: эмбеддинги токенов и позиций -> LayerNorm -> стек encoder-блоков (multi-head self-attention + FFN с GELU). Отличия: post-norm вместо pre-norm и обучаемые позиционные эмбеддинги вместо синусоидальных.

Режимы, как в CV: при `freeze_backbone=True` энкодер заморожен и учится только голова (5 634 параметра = 312 × 18 + 18), с `--unfreeze-backbone` дообучается вся модель, с lr на порядок-два меньше.

#### Что уже реализовано в шаблоне

В `scripts/train_text.py` для вас **уже написаны**:

- константы: `DATASET_NAME = "mteb/amazon_massive_scenario"`, `DATASET_CONFIG = "ru"`, `PRETRAINED_NAME = "cointegrated/rubert-tiny2"`, список `SCENARIOS` (18 сценариев по алфавиту, порядок = id класса), `NUM_CLASSES = 18`, `LABEL2ID`, `FAST_SUBSET`, `DEFAULT_LR`, `RESULTS_DIR = Path("results") / "nlp"`
- импорты вашей `collate_fn` (задание 1.4) и `masked_mean_pooling` (задание 4.1N)
- класс-адаптер `HFTextDataset` (сплит HuggingFace -> PyTorch Dataset): в `__init__` один раз токенизирует все тексты без паддинга (`truncation=True, max_length=max_len`) и переводит метки через `LABEL2ID`, `__getitem__` возвращает `(list[int], int)`, id примеров хранит в `self.ids` для `predictions.csv`
- функция `_subset(split, n)` для режима `--fast` (перемешивает сплит с фиксированным seed и берет первые `n` примеров)
- функция `set_seed(seed)`
- функции `evaluate()` и `collect_predictions()` для батчей-словарей
- функции `save_loss_curve()`, `save_confusion_matrix()` (подписи классов = `SCENARIOS`) и `save_predictions()`
- функция `main()` и CLI-парсер: полный pipeline, который вызывает ваши функции, считает test и сохраняет артефакты. Для `--model scratch` он сам собирает модель из 4.1N: `TextClassifier(vocab_size=len(tokenizer), num_classes=18, max_len=max_len, pad_idx=tokenizer.pad_token_id, pooling=pooling)`, остальные размеры по умолчанию

**Вам нужно реализовать:** `batch_collate`, `get_dataloaders`, `PretrainedTextClassifier`, `get_pretrained_encoder`, `train`.

#### Датасет

[MASSIVE](https://arxiv.org/abs/2204.08582) (Amazon, 2022) - около миллиона фраз пользователей голосовому ассистенту на 51 языке, размеченных по сценариям, интентам и слотам. Берем русскую часть и уровень сценариев: 18 классов, ровно один на фразу. Фразы короткие и разговорные, строчными, почти без пунктуации. Иногда в них есть обращение olly - так в MASSIVE зовут ассистента.

| Сценарий | О чем фразы | Пример из train | Фраз в train |
|----------|-------------|-----------------|-------------:|
| `alarm` | будильники: поставить, проверить, удалить | «разбуди меня в девять утра в пятницу» | 390 |
| `audio` | громкость и звук | «увеличь громкость пожалуйста» | 290 |
| `calendar` | встречи, события, напоминания | «кого я завтра встречаю на работе» | 1 688 |
| `cooking` | рецепты и готовка | «как долго варить яйцо вкрутую» | 211 |
| `datetime` | дата, время, часовые пояса | «какое сегодня число» | 402 |
| `email` | почта и контакты | «у меня есть новые письма» | 953 |
| `general` | приветствия, шутки, странные вопросы | «olly рассмеши меня» | 652 |
| `iot` | умный дом: свет, розетки, пылесос, кофеварка | «выключи свет в ванной» | 769 |
| `lists` | списки покупок и дел | «добавить суп в список покупок» | 539 |
| `music` | что сейчас играет, нравится или нет, настройки плеера | «как называется текущая песня» | 332 |
| `news` | новости | «какие последние новости о реформе здравоохранения» | 503 |
| `play` | включить музыку, радио, подкаст, аудиокнигу, игру | «начни плейлист классической музыки» | 1 377 |
| `qa` | факты, определения, курсы валют и акций, арифметика | «где находится эльбрус» | 1 183 |
| `recommendation` | куда сходить, что посмотреть | «что-нибудь происходит в городе на этих выходных» | 433 |
| `social` | соцсети: посты, жалобы компаниям, что нового | «перейди к самому популярному посту» | 391 |
| `takeaway` | еда навынос и доставка | «в ресторане есть доставка» | 257 |
| `transport` | такси, билеты, расписания, пробки | «мне срочно нужно такси» | 571 |
| `weather` | погода | «как там погода сегодня» | 573 |

**Загрузка:** `load_dataset("mteb/amazon_massive_scenario", "ru")` -> сплиты `"train"` (11 514), `"validation"` (2 033), `"test"` (2 974). Поля: `id` (строка), `label` (имя сценария, строка), `label_text` (то же самое), `text`, `lang`. Это русская часть MASSIVE в формате бенчмарка MTEB ([карточка датасета](https://huggingface.co/datasets/mteb/amazon_massive_scenario), лицензия apache-2.0, у исходного MASSIVE - CC BY 4.0).

Классы не сбалансированы: в train от 211 фраз (cooking) до 1 688 (calendar), разница в 8 раз. Поэтому accuracy сравнивайте не с 1/18 ≈ 0.056, а с константным ответом: если всегда отвечать calendar, на test выйдет 402 / 2 974 ≈ 0.135.

Фразы короткие: после токенизации rubert-tiny2 в среднем 9 токенов вместе с `[CLS]` и `[SEP]`, 99% фраз не длиннее 21 токена, самая длинная в test - 62 токена. Поэтому `max_len=64` ничего не обрезает, а паддинг до самой длинной фразы в батче (а не до 64) экономит время.

#### Сигнатуры и требования

**`batch_collate(batch, pad_id) -> dict[str, torch.Tensor]`**

1. На вход - список пар `(input_ids, label)` из `HFTextDataset`, `input_ids` без паддинга
2. Паддинг делайте своей `collate_fn` из задания 1.4: `input_ids, attention_mask = collate_fn(sequences, pad_id=pad_id)`
3. Метки соберите в `torch.long` формы `(B,)`
4. Верните словарь, имена ключей ровно такие (их ждут `evaluate`, `collect_predictions` и `train`):
   ```python
   {
       "input_ids":      (B, L) torch.long,
       "attention_mask": (B, L) torch.bool,  # True = настоящий токен
       "labels":         (B,)   torch.long,
   }
   ```
   где `L` - длина самой длинной фразы в батче

**`get_dataloaders(tokenizer, batch_size=64, max_len=64, num_workers=2, fast=False) -> (train_loader, val_loader, test_loader)`**

1. Загрузите датасет: `load_dataset(DATASET_NAME, DATASET_CONFIG)`
2. При `fast=True` урежьте сплиты готовой `_subset(split, n)` до размеров из `FAST_SUBSET`: 512 / 256 / 256
3. Оберните каждый сплит в `HFTextDataset(split, tokenizer, max_len)`
4. Collate-функцию соберите через `partial(batch_collate, pad_id=tokenizer.pad_token_id)`
5. Создайте `DataLoader` для каждого сплита:
   - train: `shuffle=True`, `drop_last=True`
   - val/test: `shuffle=False`, без `drop_last` (`predictions.csv` должен покрыть весь test, а `main()` проверяет, что test не перемешан)
   - для всех: `batch_size`, `num_workers`, `collate_fn`, `pin_memory=torch.cuda.is_available()`

**`PretrainedTextClassifier(backbone, num_classes, pooling="mean", dropout=0.1)`** (`nn.Module`)

- атрибуты строго с такими именами: `self.backbone = backbone`, `self.pooling = pooling`, `self.dropout = nn.Dropout(dropout)`, `self.head = nn.Linear(backbone.config.hidden_size, num_classes)` (для rubert-tiny2 это 312 -> 18). По префиксу `head.` потом идет заморозка
- `pooling` не из `{"mean", "cls"}` -> `ValueError`
- `forward(input_ids, attention_mask)`: `hidden = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state` -> pooling как в 4.1N (`masked_mean_pooling` для `"mean"`, `hidden[:, 0]` для `"cls"`) -> `self.dropout` -> `self.head` -> логиты `(B, num_classes)`. Маску в энкодер передавайте обязательно, иначе настоящие токены будут смотреть на паддинг

**`get_pretrained_encoder(num_classes, freeze_backbone=True, pooling="mean") -> nn.Module`**

1. Загрузите энкодер: `backbone = AutoModel.from_pretrained(PRETRAINED_NAME)`
2. Оберните его: `model = PretrainedTextClassifier(backbone, num_classes, pooling=pooling)`
3. Если `freeze_backbone=True`, установите `requires_grad=False` для всех параметров, имя которых (в `model.named_parameters()`) **не начинается с `"head."`**
4. Выведите в stdout число всех и обучаемых параметров, как в CV (числа примерные, для замороженной модели):
   ```
   Total parameters:     29,199,402
   Trainable parameters: 5,634 (0.019%)
   ```
   При `freeze_backbone=False` обучаемыми будут все параметры

**`train(model, train_loader, val_loader, epochs=10, lr=1e-3, device="cuda", seed=42) -> dict`**

Алгоритм тот же, что в `train_vit.py` (задание 4.2), отличие одно: батч - словарь из `batch_collate`.

1. Зафиксируйте seed: `set_seed(seed)`
2. Перенесите модель на `device`
3. Настройте:
   - `criterion = nn.CrossEntropyLoss()`
   - `optimizer = AdamW` **только по обучаемым параметрам** (`p.requires_grad == True`), `lr=lr`, `weight_decay=0.01`. У замороженной модели это только голова
   - `scheduler = CosineAnnealingLR(optimizer, T_max=epochs)`
4. Цикл по эпохам (от 1 до `epochs`):
   - `model.train()`, итерация по `train_loader`: `logits = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))` -> loss по `batch["labels"]` -> backward -> step. Накапливайте взвешенный `running_loss` (`loss.item() * labels.size(0)`), в конце эпохи делите на число примеров
   - `scheduler.step()` после эпохи, не после каждого батча
   - `evaluate(model, val_loader, criterion, device)` -> `(val_loss, val_acc)`
   - три значения в `history`
5. Верните словарь:
   ```python
   {
       "train_loss": [float, ...],  # len == epochs
       "val_loss":   [float, ...],
       "val_acc":    [float, ...],
   }
   ```

**Датасет в автотестах** не скачивается: тесты подменяют датасет, токенизатор и rubert-tiny2 маленькими фейками (крошечный случайный BERT), поэтому работают без сети. Проверяются формы и типы батчей, режим `fast`, устройство DataLoader-ов, атрибуты и pooling `PretrainedTextClassifier`, заморозка и печать числа параметров, формат `history`, что loss падает, что AdamW получает только обучаемые параметры, шаг scheduler раз в эпоху, взвешенный train loss, переключение `train()` / `eval()` и воспроизводимость с одним seed.

#### Общие требования

- **lr по режимам** (CLI подставляет сам, если не задан `--lr`): scratch 1e-3, frozen 1e-3, finetune 5e-5. При полном дообучении шаг берут на 1-2 порядка меньше, иначе большие обновления быстро сотрут то, чему энкодер научился при предобучении (catastrophic forgetting). Это разобрано в [How to Fine-Tune BERT for Text Classification?](https://arxiv.org/abs/1905.05583) (Sun et al., 2019, раздел про catastrophic forgetting)
- **Переключение режимов:** `model.train()` перед обучением, `model.eval()` перед валидацией и тестом. В `evaluate` это уже сделано вместе с `torch.no_grad()`
- **Обучение:** 10 эпох, `batch_size=64`, `max_len=64`, `pooling="mean"`, `seed=42`. Это значения CLI по умолчанию, менять их не нужно

> **Примечание о заморозке.** В BERT, как и в ViT, используется LayerNorm, а не BatchNorm, поэтому заморозки через `requires_grad=False` достаточно (см. примечание в задании 4.2 основного ДЗ). Dropout внутри замороженного энкодера при `model.train()` продолжает работать, т.е. голова учится на чуть зашумленных признаках. Так и задумано: переводить энкодер в `eval()` не нужно, пороги в 4.3N считаются для этого режима.

---

### Задание 4.3N. Три запуска и отчет

**Баллы:** артефакты трех реальных запусков 0.6 + пороги test accuracy 0.5 + `results/nlp/report.md` с ответами 0.4

#### Запуск

Из корня репозитория:

```bash
python -m scripts.train_text --model scratch                         # свой TextClassifier с нуля (4.1N)
python -m scripts.train_text --model pretrained                      # rubert-tiny2 заморожен, учится только голова
python -m scripts.train_text --model pretrained --unfreeze-backbone  # rubert-tiny2 дообучается целиком
```

Либо из ноутбука `dl_sem5_hw03_aie_nlp.ipynb`: он запускает тот же `main()` в Colab с GPU, по ячейке на запуск. GPU не обязателен, но полное дообучение rubert-tiny2 на CPU идет заметно дольше, поэтому три полных запуска удобнее гонять в Colab на T4.

Флаги по умолчанию: `--epochs 10`, `--batch-size 64`, `--max-len 64`, `--pooling mean`, `--seed 42`, `--num-workers 2`. `--lr` зависит от режима (scratch 1e-3, frozen 1e-3, finetune 5e-5). Артефакты пишутся в `results/nlp/<run_name>/`, имя по умолчанию `scratch`, `frozen` или `finetune` (с `--pooling cls` добавляется `_cls`, например `frozen_cls`). Токенизатор во всех запусках один, от rubert-tiny2, у scratch-модели `vocab_size = len(tokenizer)` = 83 828.

**Отладка.** Флаг `--fast` урезает сплиты до 512 / 256 / 256 и по умолчанию делает 1 эпоху. Удобно проверить, что код вообще работает, локально на CPU:

```bash
python -m scripts.train_text --model scratch --fast --device cpu --num-workers 0
```

Для сдачи `--fast` не подходит: он пишет в ту же папку и ставит в `metrics.json` `"fast": true`, такие запуски грейдер не принимает. После отладки перезапустите без него.

#### Артефакты

`main()` автоматически сохранит в `results/nlp/<run_name>/`:

- `metrics.json` - `train_loss`, `val_loss`, `val_acc` по эпохам, `test_acc`, `test_loss`, `num_trainable_params`, `total_params`, `training_time_sec` и `config` запуска (модель, pooling, заморозка, эпохи, batch size, lr, max_len, seed, `fast`, датасет)
- `loss_curve.png` - графики train/val loss и val accuracy
- `confusion_matrix.png` - матрица ошибок на test, 18 сценариев
- `predictions.csv` - `id,label,pred` (имена сценариев) для всех 2 974 фраз test. По нему грейдер пересчитывает accuracy

**Для сдачи приложите к репозиторию** три папки `results/nlp/scratch/`, `results/nlp/frozen/`, `results/nlp/finetune/` (по четыре файла, после реальных запусков без `--fast`) и заполненный `results/nlp/report.md`.

**Почему без весов.** В отличие от CV, `model.pt` не сохраняется. Веса rubert-tiny2 занимают ~117 МБ, а GitHub не принимает файлы больше 100 МБ. Для проверки они и не нужны: качество восстанавливается по `predictions.csv`. Если сохраняли веса для своих экспериментов, не коммитьте их.

#### Пороги test accuracy (предварительные)

| Запуск | Порог test accuracy |
|--------|--------------------:|
| `finetune` | ≥ 0.85 |
| `scratch` | ≥ 0.70 |
| `frozen` | ≥ 0.60 |

Пороги **предварительные**: их уточнят полным прогоном эталонного решения, итоговые значения будут в этом файле. Сравнивается accuracy, пересчитанная по `predictions.csv`.

Грейдер 4.3N проверяет: три папки и все файлы в них, ключи `metrics.json`, длины списков = `epochs`, `fast == false`, что `predictions.csv` покрывает весь test по `id`, что accuracy по `predictions.csv` совпадает с `test_acc` из `metrics.json` (до 1e-6) и проходит порог. Ответы в `report.md` проверяются руками.

#### Отчет: `results/nlp/report.md`

Шаблон уже лежит в `results/nlp/report.md`. Заполните таблицу трех запусков (test accuracy, время обучения, число обучаемых параметров, все из `metrics.json`) и ответьте на три вопроса, по 3-6 предложений на каждый, со ссылками на свои числа и графики:

1. Почему порядок качества у трех запусков именно такой? Что дает предобучение и что дает дообучение всего энкодера?
2. Какие сценарии лучшая модель путает чаще всего (по confusion matrix)? 2-3 примера ошибочных фраз из test (`predictions.csv`) и почему они похожи
3. Что изменится, если поменять pooling mean <-> cls у замороженной модели? Можно проверить запуском `python -m scripts.train_text --model pretrained --pooling cls` (по желанию: он сохранится в `results/nlp/frozen_cls/` и основные папки не тронет)

Тексты фраз для вопроса 2 берите из датасета по `id`, например так:

```python
import pandas as pd
from datasets import load_dataset

test = load_dataset("mteb/amazon_massive_scenario", "ru")["test"].to_pandas()
pred = pd.read_csv("results/nlp/finetune/predictions.csv", dtype={"id": str})  # папка вашей лучшей модели
errors = pred.merge(test[["id", "text"]], on="id").query("label != pred")

print(errors.groupby(["label", "pred"]).size().sort_values(ascending=False).head(10))  # частые пары
print(errors.sample(5, random_state=0))                                                # примеры фраз
```
