# Scribe extraction eval: `rule`

4 synthetic calls · micro P/R/F1 **1.00 / 0.80 / 0.89** · symptom recall (safety) **1.00** · ungrounded rate **0.00** · calls fully correct **25%**

| Field | Precision | Recall | F1 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
| first_name | 1.00 | 0.50 | 0.67 | 2 | 0 | 2 |
| last_name | 1.00 | 0.50 | 0.67 | 2 | 0 | 2 |
| dob | 1.00 | 0.75 | 0.86 | 3 | 0 | 1 |
| phone | 1.00 | 1.00 | 1.00 | 4 | 0 | 0 |
| address | 1.00 | 0.00 | 0.00 | 0 | 0 | 1 |
| city | 1.00 | 1.00 | 1.00 | 4 | 0 | 0 |
| language | 1.00 | 1.00 | 1.00 | 2 | 0 | 0 |
| insurance | 1.00 | 1.00 | 1.00 | 4 | 0 | 0 |
| member_id | 1.00 | 1.00 | 1.00 | 0 | 0 | 0 |
| caregiver_name | 1.00 | 1.00 | 1.00 | 1 | 0 | 0 |
| needs | 1.00 | 0.80 | 0.89 | 4 | 0 | 1 |
| symptoms_mentioned | 1.00 | 1.00 | 1.00 | 2 | 0 | 0 |

## Errors (for error analysis)

| Call | Field | Gold | Predicted |
|---|---|---|---|
| heldout_01 | first_name | olga | None |
| heldout_01 | last_name | petrova | None |
| heldout_01 | dob | 1952-04-30 | None |
| heldout_02 | first_name | henry | None |
| heldout_02 | last_name | cole | None |
| heldout_02 | address | 7 bay street | None |
| heldout_04 | needs | ['behavioral_health'] | [] |
