# Licence of the real-week extract

The files in this folder (`BTCUSDT.json`, `ETHUSDT.json`) hold 5-minute closing prices
of 20 weeks per coin, taken from **Binance Vision** (https://data.binance.vision/).

Binance provides that data under the
[Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International licence](https://creativecommons.org/licenses/by-nc-sa/4.0/)
(CC BY-NC-SA 4.0), as set out in the
[Binance Vision Dataset Terms](https://data.binance.vision/Binance_Vision-Terms_of_Use.pdf).
This extract is a derivative of that data, so these files are shared under the same
CC BY-NC-SA 4.0 licence, for non-commercial use only, with credit to Binance Vision.
They are **not** covered by the MIT licence of the TrustDial code.

Changes made: weekly windows were cut from the monthly 5-minute files, prices were
rounded to cents, and each week's range and forecast were computed by
`examples/extract_site_weeks.py`. TrustDial is not affiliated with or endorsed by Binance.
