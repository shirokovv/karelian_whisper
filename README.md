# Распознавание карельской речи

Сравниваем Whisper, MMS и GigaAM на карельской речи из FINKA и VepKar. Обучение и скрипт распознавания работают на Mac с Apple Silicon. Проверяли на MacBook Air M4 с 24 ГБ памяти. Все команды запускайте из корня проекта.

## Установка

Нужны Python 3.13, `curl`, системная утилита macOS `afconvert` и примерно 30 ГБ свободного места сверх исходных записей. Если Python ещё нет, поставьте его через Homebrew командой `brew install python@3.13`.

```bash
python3.13 -m venv .venv-kt3
source .venv-kt3/bin/activate
python -m pip install -r requirements.txt
python -c "import torch; assert torch.backends.mps.is_available()"
```

## Распознать один файл

Для готовой модели Whisper достаточно папки с экспортом. Если она уже есть, укажите её в `--model-dir`. Аудио можно передать в WAV или MP3, например так.

```bash
python -m kt3.transcribe speech.wav --model-dir exports/E2
```

Скрипт переведёт звук в моно 16 кГц, разобьёт длинную запись на части до 25 секунд и выведет текст по одной строке на часть. Лучше подавать речь одного человека. Для этого режима не нужны корпуса и исходные модели.

Если модель уже опубликована на Hugging Face, подставьте её ID вместо `USER/karelian-whisper-small`.

```bash
hf download USER/karelian-whisper-small --local-dir exports/E2
python -m kt3.transcribe speech.wav --model-dir exports/E2
```

## Данные для обучения

**FINKA.** На странице [Corpus of Border Karelia](https://www.kielipankki.fi/corpora/finka/) найдите версию для скачивания с аудио и разметкой. Из архива нужны три папки — Salmi, Suistamo и Suojarvi. Сохраните исходные имена файлов и вложенные каталоги. Для каждой записи нужны WAV, TXT и TextGrid с одинаковым именем до расширения. Всего 51 запись. В `kt3/roles.csv` указано, на какой дорожке говорит информант.

**VepKar.** В [корпусе КарНЦ РАН](https://dictorpus.krc.karelia.ru/) нужны аудиозаписи, расшифровки и метаданные. Список 219 номеров текстов в порядке исходной выгрузки лежит в `kt3/vepkar_ids.txt`. Чтобы повторить тот же эксперимент, сохраните порядок строк в CSV. Для другого набора записей результаты и разбиение могут отличаться.

```text
data/
  finka/
    Salmi/
      salmi_wav/Salmi_01nA_SKNA_1046_1a.wav
      salmi_txt/Salmi_01nA_SKNA_1046_1a.txt
      salmi_textgrid/Salmi_01nA_SKNA_1046_1a.TextGrid
    Suistamo/
    Suojarvi/
  vepkar/
    audio/10020_Purren_valituš.mp3
    transcripts/10020_Purren_valituš.txt
    metadata.csv
```

В VepKar номер в начале имени аудио и TXT должен совпадать с `text_id`. На каждый номер нужна одна пара файлов. `metadata.csv` сохраните в UTF-8 с разделителем-запятой. Обязательные поля в первой строке

```text
text_id,language,dialect,informants,record_place,audio_url,transcript
```

В `language` укажите язык и наречие как в корпусе, например `карельский: ливвиковское наречие Ведлозерский`. В `dialect` укажите говор, например `Ведлозерский`. В `informants` нужны сведения о дикторах для разбиения. В `audio_url` оставьте исходную ссылку, по ней группируются части одной записи. В `transcript` положите текст из TXT. Поля с запятыми или переносами строк заключите в двойные кавычки.

## Подготовка

```bash
python -m kt3.download
python -m kt3.prepare_dataset --prepare
python -m kt3.prepare_dataset --validate
```

Первая команда скачает Whisper small, MMS с адаптером `krl` и две версии GigaAM в `prepared/models/`. При подготовке данных PyTorch скачает ещё MMS_FA для привязки слов к аудио. При повторном запуске готовые файлы используются из кэша.

Скрипт выделит реплики информантов по TextGrid, исключит наложения голосов и проверит пересечения между выборками. Для VepKar он сам соберёт разбиение и выровняет обучающие записи. Предыдущие запуски для этого не нужны.

Путь к последнему набору лежит в `prepared/kt3/latest.json`. Внутри набора `stats.json` содержит часы и число сегментов, `exclusions.csv` — причины отсева. У нас получилось 10 238 пар в train, 2 111 участков в dev и 1 627 в test. В test только FINKA. Ещё 19 записей VepKar отложены для отдельной проверки.

## Обучение

Сначала можно проверить окружение на 32 обучающих парах и шести фрагментах dev.

```bash
python -m kt3.run_all --smoke --run-id smoke-1
```

Чтобы повторить основной эксперимент, запустите

```bash
caffeinate -i python -m kt3.run_all --from-scratch --run-id exp-1 --train-hours 1
```

`--train-hours` задаёт объём аудио для обучения. При значении 1 у нас получилось 500 пар, 1,009 часа. Все четыре модели учатся на этих же парах по одной эпохе. Сначала считаются B0 и B1 на dev, затем обучаются E1–E4. После выбора моделей по FINKA dev скрипт оценивает все шесть на полном test и отдельно на VepKar.

Для нового запуска выберите другой ID. Можно заранее посчитать только B0 и B1, добавив `--baselines-only` к команде запуска. Затем продолжите с тем же ID.

Посмотреть прогресс из другого терминала в корне проекта

```bash
source .venv-kt3/bin/activate
python -m kt3.run_all --status --run-id exp-1
```

После остановки продолжите с того же места.

```bash
caffeinate -i python -m kt3.run_all --resume --run-id exp-1
```

Скрипт проверит хеши кода, данных и моделей, выберет последний целый чекпоинт и пропустит готовые этапы. При изменении кода или настроек создайте новый запуск.

В `runs/kt3/exp-1/` лежат список пар `train_selection.json`, журнал шагов `logs/`, чекпоинты `checkpoints/`, лучшие веса `best/` и результаты `results/`. В `metrics.csv` есть WER и CER, в `hypotheses.json` — сравнения и доверительные интервалы.

## Результаты на FINKA test

| Модель | WER | CER |
|---|---:|---:|
| B0 · Whisper small | 94,82% | 46,82% |
| B1 · MMS krl | 84,33% | 25,36% |
| E1 · Whisper LoRA | 83,30% | 33,66% |
| E2 · Whisper, полное дообучение | 73,23% | 23,64% |
| E3 · GigaAM v3 SSL | 100,00% | 100,00% |
| E4 · GigaAM Multilingual SSL | 99,96% | 99,85% |

H1 проверяет снижение WER у LoRA минимум на 10% относительно лучшего бейзлайна на dev. Выигрыш относительно MMS составил 1,21%. По H2 многоязычная GigaAM обошла v3 на 0,04 п. п., но обе почти всю речь пропустили. Для H3 допустимое отставание LoRA от полного дообучения составляло 2 п. п. Фактически получилось 10,08 п. п.

## Веса и публикация

Для распознавания из своего запуска укажите ID и код модели. Для публикации E2 соберите отдельную папку с весами, настройками и токенизатором.

```bash
python -m kt3.transcribe speech.wav --run-id exp-1 --model E2
python -m kt3.export --run-id exp-1 --output exports/E2
python -m kt3.transcribe speech.wav --model-dir exports/E2
```

Экспорт требует новую папку. Добавьте в неё карточку модели `README.md` с данными, условиями использования, результатами и примером загрузки. Перед открытой публикацией проверьте условия распространения для [FINKA](https://www.kielipankki.fi/corpora/finka/) и [VepKar](https://dictorpus.krc.karelia.ru/en/page/how_to_cite). Для начала можно создать закрытый репозиторий на Hugging Face.

```bash
hf auth login
hf repo create USER/karelian-whisper-small --private
hf upload USER/karelian-whisper-small exports/E2 .
```

В Git попадут код, настройки и списки идентификаторов. Корпуса, кэш, веса и отчёты исключены через `.gitignore`. Отдельный эксперимент КТ2 на VepKar запускается командой `python -m kt2.run_experiment --from-scratch --run-id kt2-1` после скачивания моделей.
