# ДЗ 3, NLP-вариант раздела 4 (4N)

NLP-вариант заменяет раздел 4 (ViT на EuroSAT) разделом 4N: классификация фраз для голосового ассистента (MASSIVE, русская часть, 18 сценариев). Сначала на вашем `TransformerEncoder` из раздела 3 с нуля, потом на предобученном rubert-tiny2, замороженном и дообученном целиком. За 4N те же 3.5 балла, что и за раздел 4. Разделы 1-3 и бонус делаются как у всех, по [docs/homework.md](docs/homework.md), их проверяет тот же CI.

Текст задания: [docs/homework_nlp.md](docs/homework_nlp.md)

## Кто может выбрать

Студенты группы 2 (практика у Даниила). Если вы из другой группы и хотите NLP, сначала договоритесь со своим семинаристом. Делаете один вариант: раздел 4 (CV) или раздел 4N (NLP), оба сразу баллов не добавляют.

## Файлы варианта

| Файл | Что это |
|------|---------|
| `README_NLP.md` | этот файл |
| `docs/homework_nlp.md` | задание 4N: сигнатуры, требования, датасет, запуск, вопросы |
| `modules/text_classifier.py` | шаблон 4.1N: `masked_mean_pooling`, `TextClassifier` |
| `scripts/train_text.py` | шаблон 4.2N: данные, модель, цикл обучения + готовый `main()` |
| `results/nlp/report.md` | шаблон отчета 4.3N |
| `dl_sem5_hw03_aie_nlp.ipynb` | Colab-ноутбук: три запуска и сохранение `results/nlp/` в форк |
| `requirements-nlp-colab.txt`, `requirements-nlp-cpu.txt` | пины основного ДЗ + `transformers==5.22.2` |

Все пути новые, файлы основного ДЗ они не меняют.

## Как добавить файлы в свой форк

Работайте в ветке `my_solution`, как в основном [README](README.md).

Если файлы NLP-варианта уже лежат в основном репозитории ДЗ 3, подтяните их:

```
git checkout my_solution
git pull upstream main
```

Если получили архив, распакуйте его в корень своего форка с сохранением путей, проверьте `git status` (должны появиться только новые файлы) и закоммитьте:

```
git add README_NLP.md docs/homework_nlp.md modules/text_classifier.py scripts/train_text.py results/nlp/report.md dl_sem5_hw03_aie_nlp.ipynb requirements-nlp-colab.txt requirements-nlp-cpu.txt
git commit -m "Add NLP variant files"
git push origin my_solution
```

## Окружение

- локально на CPU: `pip install -r requirements-nlp-cpu.txt`
- свой GPU: `pip install -r requirements-gpu.txt`, потом `pip install transformers==5.22.2`
- Colab: зависимости ставит ноутбук `dl_sem5_hw03_aie_nlp.ipynb` из `requirements-nlp-colab.txt`

## Порядок работы

Разделы 1-3 по `docs/homework.md` (для 4N обязательно нужны `collate_fn` из 1.4 и `TransformerEncoder` из 3.2) -> 4.1N и 4.2N -> проверка кода локально с `--fast` -> три полных запуска в Colab или на своем GPU -> `results/nlp/report.md` -> PR

## Сдача

- тот же PR, что и у всех: из ветки `my_solution` вашего форка в `upstream/main`. В название PR добавьте `[NLP]`, например `[NLP] Homework solution`
- в PR: код, три папки `results/nlp/scratch/`, `results/nlp/frozen/`, `results/nlp/finetune/` после реальных запусков (без `--fast`) и заполненный `results/nlp/report.md`. Веса моделей не коммитьте
- `student.json` заполняете как все: номер ИСУ и бонус, если делаете

## Бонусы

Подходят B1 (`"b1_drift"`, детекция дрифта эмбеддингов вашего `TransformerEncoder`) и B3 (`"b3_smiles_property"`, растворимость молекул по SMILES, там тот же masked mean pooling). B2 и B4 строятся на дообученной ViT из задания 4.2 (`results/model.pt`), поэтому в NLP-варианте их нет. Подробности в [docs/bonus/README.md](docs/bonus/README.md).

## Кто ставит баллы

- разделы 1-3 и бонус: CI основного репозитория, как у всех
- раздел 4 в CI у вас будет 0, так и должно быть: CI проверяет ViT
- раздел 4N (3.5 балла) ставит Даниил: автотесты 4.1N и 4.2N и проверка артефактов 4.3N своим грейдером, `report.md` читается руками
