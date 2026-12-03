# Unharmonized suggestions

Input `/mnt/disks/data/kanta/engine/kanta_R15_dev_2026_12_03/kanta_R15_dev_2026_12_03.parquet`. 566 groups (test × unit, rows with a numeric value), 3,588,385 rows: 38 decidable with ≥ 1,000 failed rows (180,028 rows), 528 not decidable with ≥ 1,000.

| Result | Confidence | Groups | Rows |
| --- | --- | ---: | ---: |
| Suggest fix | High | 18 | 96,332 |
| Suggest fix | Medium | 9 | 27,963 |
| Unit is right: no unit fix | High | 3 | 7,686 |
| Review: values and ranges disagree |  | 1 | 1,191 |
| No unit fits |  | 7 | 46,856 |
| Not decidable: ignored in the harmonisation table |  | 29 | 256,715 |
| Not decidable: not approved in the harmonisation table |  | 28 | 651,556 |
| Not decidable: error in the harmonisation table |  | 17 | 60,667 |
| Not decidable: test not in the harmonisation table |  | 405 | 1,973,146 |
| Not decidable: test has no approved row in the table |  | 4 | 39,830 |
| Not decidable: too few harmonized rows |  | 32 | 151,820 |
| Not decidable: no conversion into the concept's unit |  | 13 | 274,623 |

| Concept | Groups | Rows |
| --- | ---: | ---: |
| Concept taken from the test's other units | 25 | 131,702 |
| Error in the harmonisation table | 17 | 60,667 |
| Ignored in the harmonisation table | 29 | 256,715 |
| Mapped in the table, conversion failed | 18 | 323,415 |
| No concept in the table | 409 | 2,012,976 |
| Not approved in the harmonisation table | 63 | 785,594 |
| Test maps to several concepts | 5 | 17,316 |

## Secondary-injection rules

| Validation | Rules |
| --- | ---: |
| Confirmed | 33 |
| Disagrees | 1 |
| No effect | 9 |
| Not confirmed | 2 |
| Cannot check | 18 |
| Not applied | 2 |
