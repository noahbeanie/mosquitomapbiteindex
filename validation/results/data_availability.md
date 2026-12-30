# Data availability for the v1.0.1 validation round

| Source | Status | Format | Years | Species | License / terms | Automatic fetch |
|---|---|---|---|---|---|---|
| CDC ArboNET WNV | Available | CSV county-year and state-year | 1999–2025 | Human cases; non-human activity flag only | US government public domain | Yes, `fetch_arbonet.py` |
| MMCD Twin Cities | Partial | Annual PDF reports; interactive dashboards | Reports cached for 2019–2021 and 2023 | Groups in CO2 traps; species tables for some traps | Map pages prohibit scraping | PDFs yes; trap nights no |
| California VectorSurv | Needs account | Gateway export; open-data portal | Agency-dependent; open data lagged 18 months | Species-level inside the Gateway | CalSurv permission required | No |
| Lee County MCD | Already on town scorecard | VecDyn / district records | 2008–2018 on the scorecard | Species | VecDyn terms | Not a new cohort |
| Manatee County | Already used | Zenodo CSV | 2012–2016 files; longer VecDyn series | Species | CC BY 4.0 | Already fetched by existing scripts |
| Orange County | Already used | Zenodo CSV | 2012–2017 files | Species | CC BY 4.0 | Already fetched by existing scripts |
| Anastasia / St Augustine | Already used | Zenodo CSV | BG-Sentinel 2014–2017 | Species | CC BY 4.0 | Already fetched by existing scripts |
| Florida Keys Marathon | Available | CSV | 2018–2021 | Species | CC0 | Yes, `fetch_independent_florida.py` |
| Polk County TrapResults | Public API, empty | ArcGIS JSON | unknown | Total females only | County GIS | Probe only; count was 0 |
| NYC / Baton Rouge / New Orleans / Miami-Dade mosquito complaints | Available | Socrata or ArcGIS, daily counts cached | 2016–2026, 2019–2026, 2012–2026, 2017–2026 | Complaints, not species | See `complaints_datasets.json` | Yes, `fetch_complaints.py` |
| Miami-Dade landing rates | Available | ArcGIS table | 2017–2026 | Landing rate, not species | County GIS, licence not stated | Yes, `fetch_complaints.py` |
