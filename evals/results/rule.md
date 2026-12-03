# Scribe extraction eval: `rule`

8 synthetic calls · micro P/R/F1 **1.00 / 0.99 / 0.99** · symptom recall (safety) **1.00** · ungrounded rate **0.00** · calls fully correct **88%**

| Field | Precision | Recall | F1 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
| first_name | 1.00 | 1.00 | 1.00 | 8 | 0 | 0 |
| last_name | 1.00 | 1.00 | 1.00 | 8 | 0 | 0 |
| dob | 1.00 | 1.00 | 1.00 | 8 | 0 | 0 |
| phone | 1.00 | 1.00 | 1.00 | 8 | 0 | 0 |
| address | 1.00 | 1.00 | 1.00 | 4 | 0 | 0 |
| city | 1.00 | 0.88 | 0.93 | 7 | 0 | 1 |
| language | 1.00 | 1.00 | 1.00 | 4 | 0 | 0 |
| insurance | 1.00 | 1.00 | 1.00 | 8 | 0 | 0 |
| member_id | 1.00 | 1.00 | 1.00 | 1 | 0 | 0 |
| caregiver_name | 1.00 | 1.00 | 1.00 | 2 | 0 | 0 |
| needs | 1.00 | 1.00 | 1.00 | 14 | 0 | 0 |
| symptoms_mentioned | 1.00 | 1.00 | 1.00 | 3 | 0 | 0 |

## Errors (for error analysis)

| Call | Field | Gold | Predicted |
|---|---|---|---|
| call_07 | city | bellevue | None |
