# Data

The notebook reads `data/jpn.txt`: the English–Japanese sentence pairs from the
[Tatoeba project](https://tatoeba.org), packaged by [ManyThings.org](https://www.manythings.org/anki/)
as `jpn-eng.zip`.

Get it with

```bash
bash scripts/download_data.sh
```

or download `jpn-eng.zip` by hand from https://www.manythings.org/anki/ and put the
`jpn.txt` inside it here. The file has three tab-separated columns (English,
Japanese, attribution) and 117,022 rows; the notebook checks the row count.

The file is not committed to this repository. Tatoeba sentences are licensed
CC BY 2.0 FR; the attribution column credits each sentence's contributors.
