# Public-data habitat fallback evaluation

Linear maps from NWI, NLCD, WorldCover, and MIrAD features to the 333
existing Jev scores, with 5-degree longitude hold-out.

| Field | Hold-out Spearman | Hold-out MAE | In-sample Spearman |
| --- | --- | --- | --- |
| wet | 0.287 | 0.157 | 0.435 |
| oasis | 0.604 | 0.185 | 0.681 |
| arid | 0.604 | 0.175 | 0.677 |
| tidal | 0.566 | 0.119 | 0.614 |
| canals | 0.524 | 0.133 | 0.577 |
| ret_ponds | 0.461 | 0.149 | 0.525 |
| urban | 0.653 | 0.337 | 0.685 |

Wet-gate agreement: 0.844 (majority baseline 0.847). Oasis-gate agreement: 0.778 (majority baseline 0.715).

Do not ship the public-data fallback. Hold-out reconstruction of the Jev wet and oasis scores is too weak to preserve the calibrated gates.

