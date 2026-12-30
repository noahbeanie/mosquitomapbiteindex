# Weekly complaints and landing rates against the v1.0.1 index

The packaged hourly index was run on Open-Meteo weather. The shipped model was
not changed. Complaints are a noisy proxy for people being bothered: they mix
biting, noticing, calling, and how a city codes the request.

Reproduce:

```
python validation/fetch_complaints.py
python validation/complaints_index_test.py
```

Scores are Spearman rank correlations of weekly series in the local mosquito
season. "Index" is the weekly mean of the daily peak 0–10 score. "Unweighted
catch" is the weekly mean of the sum of guild trap-catch predictions, without
human-biting weights. Calendar is the other years' mean for that ISO week.

| Place | Outcome | Index within season | Index between years | Index beyond calendar | Calendar alone | Temperature all weeks | Unweighted catch all weeks | Index all weeks |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| New York City | 311 complaints | 0.57 | 0.41 | 0.34 | 0.30 | 0.29 | 0.04 | 0.54 |
| Baton Rouge | MARC requests | 0.40 | −0.40 | 0.01 | 0.06 | 0.30 | 0.01 | 0.03 |
| New Orleans | 311 complaints | 0.33 | 0.46 | 0.29 | 0.11 | 0.09 | 0.24 | 0.28 |
| Miami-Dade | service requests | 0.32 | 0.32 | 0.17 | 0.19 | 0.30 | 0.21 | 0.26 |
| Miami-Dade | landing rates | 0.25 | −0.20 | 0.17 | 0.37 | 0.20 | 0.12 | 0.27 |

Weekday adjustment barely moved New York, New Orleans, or Miami-Dade request
scores. Baton Rouge requests are concentrated on weekdays (Sunday mean 0.01);
after adjustment the index all-weeks score rose from 0.03 to 0.11, still near
the calendar. Dropping weeks that contain a federal holiday did not change the
picture.

The RESEARCH.md pass mark was a higher rank correlation with complaints for the
bite-weighted index than for unweighted catch. That holds in New York (0.54
against 0.04), New Orleans (0.28 against 0.24), Miami-Dade requests (0.26
against 0.21), and Miami-Dade landing rates (0.27 against 0.12). It does not
hold in Baton Rouge, where both sit near zero across all weeks and unweighted
catch is slightly higher within a season (0.49 against 0.40).

Baton Rouge request totals rose from 2019 to 2024. Those yearly totals follow
temperature (between-years 0.81) and not the index (−0.40). That can be weather,
reporting effort, or both. New Orleans counts after 2019 are only a few hundred
a year. Miami-Dade request volume fell sharply in 2020–2021.

Miami-Dade landing rates are inspector counts, not household reports. Only 82
season weeks had enough inspection days to score. The calendar beat the index
there (0.37 against 0.27).
