# Task and metric

The original training file has 19,876 rows. Validation has 3,621 and Test has 3,349. Each CSV contains a string chat identifier, a vertical and an ordered JSON payload. A false side flag identifies the buyer. Labeled files also contain the target. Preserve row order and treat price strings as text.

The output has exactly two columns, `chat_id,target_price`, one row per Test ID. Use the highest active offer made by the buyer. Copy one continuous substring from a buyer message. Never normalize the returned text. Use uppercase `NONE` if there is no offer. Numbers may describe dates, quantities or a previous deal.

For each of Goods, Transport, Realty and Services let C count exact non-NONE matches, P predicted prices and T labeled prices. F1 equals 2C/(P+T), with zero for an empty denominator. The unweighted mean is the Stepik Macro-F1 used here. Correct NONE answers do not enter C. A boundary error can lose a match even when the numeric value is right. See [metric implementation](../../src/metrics.py).
