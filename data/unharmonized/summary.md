# Unharmonized suggestions

Input `/mnt/disks/data/kanta/engine/kanta_R15_dev_2026_12_01/kanta_R15_dev_2026_12_01.parquet`. 558 groups (test × unit, rows with a numeric value), 3,310,769 rows: 36 decidable with ≥ 1,000 failed rows (173,212 rows), 522 not decidable with ≥ 1,000.

| Result | Confidence | Groups | Rows |
| --- | --- | ---: | ---: |
| Suggest fix | High | 17 | 90,763 |
| Suggest fix | Medium | 8 | 26,716 |
| Unit is right: no unit fix | High | 3 | 7,686 |
| Review: values and ranges disagree |  | 1 | 1,191 |
| No unit fits |  | 7 | 46,856 |
| Not decidable: ignored in the harmonisation table |  | 29 | 256,715 |
| Not decidable: not approved in the harmonisation table |  | 28 | 651,556 |
| Not decidable: error in the harmonisation table |  | 17 | 61,263 |
| Not decidable: test not in the harmonisation table |  | 401 | 1,924,402 |
| Not decidable: test has no approved row in the table |  | 4 | 39,830 |
| Not decidable: too few harmonized rows |  | 32 | 152,690 |
| Not decidable: no conversion into the concept's unit |  | 11 | 51,101 |

| Concept | Groups | Rows |
| --- | ---: | ---: |
| Concept taken from the test's other units | 23 | 155,986 |
| Error in the harmonisation table | 17 | 61,263 |
| Ignored in the harmonisation table | 29 | 256,715 |
| Mapped in the table, conversion failed | 16 | 69,663 |
| No concept in the table | 405 | 1,964,232 |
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
